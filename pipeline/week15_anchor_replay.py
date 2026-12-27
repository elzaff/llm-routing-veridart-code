"""Fixed policy replay. No generation, training, or inference access to private labels."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .prompts import extract_code, render_prompt
from .schema import Task
from .week12_data import Case, MAIN, ROOT, _frozen, archived, group_key, load_cases, public_draft, public_request
from .week12_policy import EXPERT, FAST, PLAIN, THINK
from .week12_report import _paired, _write_csv
from .week15 import OUT, replay
from .week15_anchor import Anchor
from .week15_anchor_transfer import CAP, metadata
from .week15_cascade_replay import grid_cases
from .week15_grid import ROOT as MCI, _digest, _load, _meta
from .week15_guarded import Guarded
from .week15_holdout import tasks as grid_tasks
from .week15_pair import load, summarize
from .week15_policy import context

RESULTS = OUT / 'anchor'
SMOKE = Path('runs/smoke_think')
POLICY = '15439e1391d716d10a47eebbddb4f01e2ef1e8900020c8a5feb1178cf1762779'
PAIR = '938cd07f2d5ab033caef823335403302a2f7785f4e46f5dc0046f852a3dabba2'
ARCHIVE = {
    'tasks.jsonl': 'da07c1023946e0236e97a48985636a0b823f58362b218318bbbc5abfd28e1f8e',
    'runs_sandbox.jsonl': '675152ea7c744c463a64612e34731f98524dc440fde0a889dbaa125c7371cd15',
}
MENU = (EXPERT, THINK, FAST, PLAIN)
REDUCED = (EXPERT, FAST, PLAIN)


def _case(t, rows):
    req = public_request(t)
    source = t['metadata']['sample_source']
    drafts, truth = {}, {}
    for mode, r in rows.items():
        if any(type(r[k]) is not bool for k in ('full_tests_ok', 'sample_tests_ok', 'compile_ok')):
            raise ValueError('Missing archived verdict')
        drafts[mode] = public_draft(r, extract_code(r['answer']), req.has_tests or source == 'format_only')
        truth[mode] = int(r['full_tests_ok'])
    # Neither local GPU costs nor historical dollar estimates enter this comparison.
    return Case(t['task_id'], group_key(t), 0, 0, t['task_type'], source, req, drafts, truth,
                dict.fromkeys(drafts, 0.), dict.fromkeys(drafts, 0.))


def pair_cases():
    sample, run = load()
    report = json.loads((OUT/'pair100_report.json').read_text('utf8'))
    recovery = json.loads((OUT/'pair100_native.json').read_text('utf8'))
    if not (report['run'] == recovery['run'] == run == PAIR and summarize(report['decisions']) == report['summary']):
        raise ValueError('Pair100 inputs changed')
    cases = []
    for i, (t, old) in enumerate(zip(sample, report['decisions'], strict=True)):
        rows = {}
        for mode in sorted({EXPERT, *old['calls']}):
            r = _load(MCI/'pair100'/'raw'/mode/f'{i:02}.json', _meta(mode, t, i, run))
            if mode != FAST and _digest({k:v for k,v in r.items() if k != 'full_tests_ok'}) != recovery['prior'][f'{mode}/{i}']:
                raise ValueError('Previously sealed draft changed')
            rows[mode] = r
        case = _case(t.to_dict(), rows)
        if (case.task_id != old['task_id'] or case.truth[EXPERT] != old['expert']
                or case.truth[old['returned']] != old['passed'] or case.truth[old['calls'][0]] != old['first_passed']):
            raise ValueError('Pair100 verdict changed')
        cases.append(case)
    return cases


def _read_archive(name):
    raw = (SMOKE/name).read_bytes().replace(b'\r\n', b'\n')
    if sha256(raw).hexdigest() != ARCHIVE[name]:
        raise ValueError(f'Changed smoke archive: {name}')
    return map(json.loads, raw.splitlines())


def smoke_cases(development):
    def norm(s):
        return ''.join(s.casefold().split())

    groups = {c.group for c in development}
    prompts = {norm(c.prompt) for c in development}
    sources = [Task.from_dict(json.loads(line)) for line in _frozen(ROOT/'tasks.jsonl')]
    sources.extend(grid_tasks())
    sources.extend(load()[0])
    prompts.update(norm(s) for t in sources for s in (t.description, render_prompt(t)))
    tasks = {t['task_id']: t for t in _read_archive('tasks.jsonl')
             if group_key(t) not in groups and not any(norm(s) in prompts for s in
                 (t['description'], public_request(t).prompt, render_prompt(Task.from_dict(t))))}
    rows = {tid: {} for tid in tasks}
    digest = sha256()
    for row in _read_archive('runs_sandbox.jsonl'):
        tid, model = row['task_id'], row['model_id']
        if tid not in tasks or model not in REDUCED:
            continue
        path = Path(row['raw_output_path'].replace('\\', '/'))
        if ('..' in path.parts or not path.is_relative_to(SMOKE/'raw') or row['run_id'] != 0
                or model in rows[tid] or path.parent.name != model):
            raise ValueError('Unexpected archive cell')
        raw = path.read_bytes().replace(b'\r\n', b'\n')
        digest.update(sha256(raw).digest())
        rows[tid][model] = dict(row, answer=raw.decode('utf8'))
    if len(tasks) != 37 or any(set(cells) != set(REDUCED) for cells in rows.values()):
        raise ValueError('Unexpected independent coverage')
    # Older direct-only transfer experiments used a wider pool than this policy.
    # Report reuse separately: these are not 37 newly authored problems.
    older = {group_key(json.loads(line)) for line in _frozen(MAIN/'tasks.jsonl')}
    overlap = len(older & {group_key(t) for t in tasks.values()})
    return [_case(t, rows[tid]) for tid, t in tasks.items()], digest.hexdigest(), overlap


def compare(name, cases, menu=MENU, *, policy=None):
    if policy is None:
        policy = Anchor()
    rows, controls = [], []
    for case in cases:
        # Menu is fixed across the block, never inferred per-task from the sparse archive.
        # Missing purchased cells raise rather than dropping a task or substituting 8B.
        r = replay(case, policy, allowed=menu)
        expert = case.truth[EXPERT]
        r.update(expert=expert, tokens=sum(case.drafts[m].output_tokens for m in (r['first'], r['second']) if m),
                 expert_tokens=case.drafts[EXPERT].output_tokens)
        for k in ('api', 'gpu', 'oracle', 'joint', 'gate', 'risk', 'gain'):
            del r[k]
        rows.append(r)
        controls.append(dict(group=case.group, passed=expert, api=0., gpu=None))
    stats, = _paired(name, {'anchor':[dict(r, api=0., gpu=None) for r in rows], 'expert':controls}, 'anchor')
    _write_csv(RESULTS/f'{name}.csv', rows)
    return dict(n=len(rows), groups=stats['groups'], menu=menu,
                **{k:sum(r[k] for r in rows) for k in ('passed','first_passed','expert','tokens','expert_tokens','calls')},
                wins=sum(r['passed'] > r['expert'] for r in rows), losses=sum(r['passed'] < r['expert'] for r in rows),
                delta_pp=stats['delta_accuracy_pp'], ci95_pp=[stats['ci_low_accuracy_pp'],stats['ci_high_accuracy_pp']],
                worst_leave_one_group_pp=stats['loo_worst_delta_accuracy_pp'],
                by_kind={kind:{k:sum(r[k] for r in rows if r['task_type']==kind) for k in ('passed','expert')}
                         for kind in sorted({c.task_type for c in cases})},
                first=Counter(r['first'] for r in rows), returned=Counter(r['returned'] for r in rows))


def full_menu_bounds(cases):
    """Bound missing purchases without imputing their answers as passes or failures."""
    known = unknown = 0
    for c in cases:
        try:
            known += replay(c, Anchor(), allowed=MENU)['passed']
        except KeyError as exc:
            if exc.args != (THINK,):
                raise
            unknown += 1
    return dict(missing=unknown, min_passed=known, max_passed=known+unknown)


def transfer_inputs(cases):
    """Select missing purchases by public contract, never by baseline success."""
    tasks = {t['task_id']:t for t in _read_archive('tasks.jsonl')}
    experts = {r['task_id']:r for r in _read_archive('runs_sandbox.jsonl') if r['model_id'] == EXPERT}
    items = {}
    for i,c in enumerate(cases):
        if context(c.request) != 'forward':
            continue
        r = experts[c.task_id]
        if r['max_tokens'] != CAP:
            raise ValueError('Expert budget mismatch')
        expert = {key:r[key] for key in ('compile_ok', 'sample_tests_ok', 'output_tokens', 'prompt_tokens',
                                          'reasoning_tokens', 'max_tokens')}
        expert['answer'] = Path(r['raw_output_path'].replace('\\', '/')).read_text('utf8')
        items[str(i)] = dict(task=tasks[c.task_id], expert=expert)
    return dict(pair_run=PAIR, policy=POLICY, items=items)


def supplement(cases, data, path):
    extras = json.loads(path.read_text('utf8'))
    run = _digest(data)
    if (extras['run'] != run or extras['rows'].keys() != data['items'].keys()
            or extras['choices'].keys() != extras['rows'].keys()):
        raise ValueError('Transfer supplement does not match pinned requests')
    for key,r in extras['rows'].items():
        i = int(key)
        c = cases[i]
        meta = metadata(Task.from_dict(data['items'][key]['task']), i, run)
        if (any(r[k] != v for k,v in meta.items()) or not 0 < r['output_tokens'] <= CAP
                or r['finish_reason'] not in ('stop', 'length') or r['expert_regraded'] != c.truth[EXPERT]
                or any(type(r[k]) is not bool for k in ('compile_ok','sample_tests_ok','full_tests_ok'))):
            raise ValueError('Invalid supplement or divergent comparator grade')
        c.drafts[THINK] = public_draft(r, extract_code(r['answer']), True)
        c.truth[THINK] = int(r['full_tests_ok'])
        c.api[THINK] = c.gpu[THINK] = 0.
        d = Anchor().route(c.request, c.drafts.__getitem__, allowed=MENU)
        if [d.first, d.second, d.returned] != extras['choices'][key]:
            raise ValueError('Sealed transfer decision changed')
    return _digest(extras)


def main():
    if sha256(Path(__file__).with_name('week15_anchor.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest() != POLICY:
        raise ValueError('Anchor changed after freeze')
    pilot, raw = load_cases(ROOT, archived())
    grid, chat, digest = grid_cases()
    frozen = json.loads((OUT/'cascade'/'summary.json').read_text('utf8'))
    if raw != frozen['pilot_sha256'] or digest != frozen['grid_sha256']:
        raise ValueError('Historical data changed')
    pair = pair_cases()
    smoke, smoke_hash, overlap = smoke_cases(pilot + grid + pair)
    RESULTS.mkdir(exist_ok=True)
    result = dict(policy_sha256=POLICY, pilot_sha256=raw, grid_sha256=digest, pair_run=PAIR,
                  smoke_files=ARCHIVE, smoke_raw_sha256=smoke_hash, smoke_groups_in_older_direct_pool=overlap,
                  design='Development replay: pilot, grid, Pair100. Grid chat removes public checks. '
                         'Archive transfer: smoke excluding development source groups and exact prompts; '
                         'shorter caps, smoke_full adds four new 4B Thinking purchases. Guarded is post hoc '
                         'on all cohorts. Paired bootstrap by group, 5000 draws seed 42.',
                  pilot=compare('pilot', pilot), pilot_reduced=compare('pilot_reduced', pilot, REDUCED),
                  grid=compare('grid', grid), chat=compare('chat', chat),
                  pair100=compare('pair100', pair), smoke=compare('smoke', smoke, REDUCED),
                  smoke_full_menu_bounds=full_menu_bounds(smoke))
    inputs = transfer_inputs(smoke)
    if len(inputs['items']) != result['smoke_full_menu_bounds']['missing']:
        raise ValueError('Missing purchases other than forward predictions')
    path = MCI/'anchor37'
    path.mkdir(exist_ok=True)
    (path/'inputs.json').write_text(json.dumps(inputs, sort_keys=True), encoding='utf8')
    guarded = Guarded()
    result['guarded_sha256'] = sha256(Path(__file__).with_name('week15_guarded.py').read_bytes().replace(
        b'\r\n', b'\n')).hexdigest()
    for name, cases in [('pilot',pilot), ('grid',grid), ('pair100',pair)]:
        result['guarded_'+name] = compare('guarded_'+name, cases, policy=guarded)
    if (path/'supplement.json').exists():
        result['supplement_sha256'] = supplement(smoke, inputs, path/'supplement.json')
        result['smoke_full'] = compare('smoke_full', smoke)
        result['guarded_smoke'] = compare('guarded_smoke', smoke, policy=guarded)
    (RESULTS/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf8')
    for key, group in result.items():
        if isinstance(group, dict) and 'passed' in group:
            print(key, group['passed'], 'vs', group['expert'], group['ci95_pp'], group['calls'], group['tokens'])
    if 'smoke_full' not in result:
        print('Incomplete full menu:', result['smoke_full_menu_bounds'])


if __name__ == '__main__':
    main()
