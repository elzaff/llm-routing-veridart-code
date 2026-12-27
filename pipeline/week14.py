"""Reproduce Week 14 against frozen Week 13 decisions. Never generate during grading."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

from .prompts import extract_code
from .week12_data import MAIN, ROOT, _frozen
from .week12_hybrid import _grade
from .week12_policy import EXPERT, FAST, PLAIN
from .week12_report import _paired, _write_csv
from .week13_recovery import WEEK, reference, run_archives
from .week13_wasi import DIGEST
from .week14_budget import HIGH, LOW, second_model_budget
from .week14_policy import allocate, classify
from .week14_witness import recover

DEST = Path('weeks/week14_failure_routing')
OUT = DEST / 'results'
ANSWERS = DEST / 'answers/algorithm.json'
W11 = Path('weeks/week11_thinking_budget/per_run.csv')
ANSWER_SHA = '167b8f9a08d17754bf40d91711d096925af24b16115b048ee6f3a1799f41a5cc'
FROZEN = {
    W11: '46a95170642a30e795cfad35008dc3803202242a6e05ec4f14d973ae99b7b7cb',
    WEEK / 'results/pilot_decisions.csv': '41de3ece2472f290e9e49417f7a603026de4c68938d999e3ebd55f7cc046f368',
    WEEK / 'results/transfer_decisions.csv': '3f2d1a7807eeef56b5923cda5214c0e44ad664363426b5d985f5c82e3606d127',
    WEEK / 'results_local/pilot_changes.csv': '7ff8fb1092ad139857bd9fea419b56d7917dfe6b4fc1dd4a1eb8554cbe3703ca',
    WEEK / 'results_local/transfer_changes.csv': '1ea85f95c18cd5e8d3ee7120e66519ec8e78c9bc7fd5d0f9f4313856b282fe1c',
    WEEK / 'results_selective/pilot_changes.csv': '9f236ccbcc3a635c08786b570c63fe1b243b9ed6f3210ead9a6a83612f18286e',
    WEEK / 'results_selective/transfer_changes.csv': 'e93e0ee496b8245c740dacc7479b1f77c2b70729133bc34e873e888c43587846',
}


@dataclass(frozen=True, slots=True)
class Result:
    passed: int
    joint: int | None
    calls: int
    qwen: float
    action: str
    external: int = 0


def _hash(path):
    return sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def controls(dataset, cases):
    original = reference(dataset, cases)
    base = [Result(r['passed'], r['joint'], r['calls'], r['api'], r['returned']) for r in original]
    lookup = {(c.task_id, c.run_id): i for i, c in enumerate(cases)}
    policies = {}
    for source, policy, key, expected in [('local', 'draft_after', 'w13_local', (494, 5895)),
                                          ('selective', 'specialist_all', 'w13_max', (503, 5982))]:
        rows = list(base)
        with (WEEK / f'results_{source}/{dataset}_changes.csv').open(encoding='utf8') as f:
            for r in csv.DictReader(f):
                if r['policy'] != policy:
                    continue
                i = lookup[r['task_id'], int(r['run_id'])]
                if (rows[i] is not base[i] or int(r['original']) != base[i].passed
                        or r['group'] != cases[i].group or r['first'] != original[i]['first']):
                    raise ValueError('Unmatched Week 13 intervention')
                y = int(r['new'])
                rows[i] = Result(y, y * int(r['public']), int(r['calls']), float(r['qwen_api']),
                                 r['action'], int(r['second'] == 'specialist'))
        if sum(r.passed for r in rows) != expected[dataset == 'transfer']:
            raise ValueError('Changed Week 13 scores')
        policies[key] = rows
    return original, policies


def checkpoints(tasks):
    other = {t['task_id']: t for t in map(json.loads, Path('runs/week11/tasks.jsonl').read_text(encoding='utf8').splitlines())}
    if len(other) != 40 or any(t[field] != tasks[tid][field] for tid, t in other.items()
                               for field in ('description', 'signature', 'sample_tests', 'tests')):
        raise ValueError('Week 11 problem/contract mismatch')
    with W11.open(encoding='utf8') as f:
        return {(row['task_id'], int(row['run_id']), int(row['max_tokens'])): row
                for row in csv.DictReader(f) if row['model_id'] == EXPERT}


def _budget_result(checkpoint, first_cost, prompt_tokens):
    # Same 8B model revision, frozen task, prompt template and tokenizer as the original grid.
    qwen = first_cost + 0.50 * (prompt_tokens + 3 * int(checkpoint['output_tokens'])) / 1e6
    passed = int(checkpoint['full_tests_ok'] == 'True')
    return Result(passed, None if passed else 0, 2, qwen, 'w11_8b_' + checkpoint['max_tokens'])


def _public_plan(cases, tasks, original, pool):
    failures, attempts, literal_cache = {}, {}, {}
    for i, (case, row) in enumerate(zip(cases, original, strict=True)):
        if not row['first']:
            continue
        draft = case.drafts[row['first']]
        if case.kind == 'literal' and case.prompt.startswith('Find arguments for which'):
            key = case.prompt, draft.code
            if key not in literal_cache:
                literal_cache[key] = recover(pool, *key)
            attempts[i] = literal_cache[key]
        if not case.has_tests:
            continue
        evidence = classify(case.prompt, draft, tuple(tasks[case.task_id]['sample_tests']))
        if evidence is not None:
            if not row['second'] or row['calls'] != 2:
                raise ValueError('Expected a paid fallback in control')
            failures[i] = evidence
    return failures, attempts


def _program_plan(cases, tasks, failures, grader, cache):
    codes = {r['request_sha256']: extract_code(r['raw']) for r in cache['rows']}
    if len(codes) != len(cache['rows']):
        raise ValueError('Duplicate specialist response')
    result = {}
    for i, evidence in failures.items():
        if evidence.kind != 'program' or evidence.prompt_hash in result:
            continue
        code = codes[evidence.prompt_hash]
        task = tasks[cases[i].task_id]
        verdict = grader.score(code, tuple(task['sample_tests'])) if code else 'empty'
        result[evidence.prompt_hash] = code, verdict
    return result


def _compare(dataset, cases, policies, comparisons):
    stats = []
    scores = {name: [dict(group=c.group, passed=r.passed, api=None if r.external else r.qwen, gpu=None)
                     for c, r in zip(cases, rows, strict=True)] for name, rows in policies.items()}
    for name, refs in comparisons.items():
        effects = _paired(dataset, {k: scores[k] for k in (name, *refs)}, name)
        for effect in effects:
            ref = effect['comparator']
            changes = [a.passed - b.passed for a, b in zip(policies[name], policies[ref], strict=True)]
            effect.update(fixes=changes.count(1), harms=changes.count(-1),
                          changed_groups=len({c.group for c, d in zip(cases, changes) if d}))
            for key in list(effect):
                if 'gpu_usd' in key:
                    del effect[key]
        stats.extend(effects)
    _write_csv(OUT / f'{dataset}_paired.csv', stats)


def _metrics(rows):
    n = len(rows)
    external = sum(r.external for r in rows)
    subtotal = 1000 * fmean(r.qwen for r in rows)
    joint = None if any(r.joint is None for r in rows) else sum(r.joint for r in rows)
    if any(not 0 <= r.external <= r.calls <= 2 for r in rows):
        raise ValueError('Invalid external accounting or more than two purchases')
    return dict(n=n, passed=sum(r.passed for r in rows), accuracy_pct=100*fmean(r.passed for r in rows),
                joint_passed=joint, calls=sum(r.calls for r in rows), max_calls=max(r.calls for r in rows),
                external_calls=external, external_pct=100*external/n, qwen_usd_1k=subtotal,
                total_model_usd_1k=None if external else subtotal,
                max_external_usd_per_call_at_5=(5-subtotal)*n/(1000*external) if external else None)


def _model_audit(dataset, cases, policies):
    """Separate the same-pool model gate from the quality of a tool-augmented answer."""
    # The transfer archive contains no guarded_pure policy. Do not treat
    # literal-tool answers as selections from the three-model menu.
    strong = EXPERT if dataset == 'pilot' else PLAIN
    for name in ('always_fast', 'always_strong', 'public_cascade'):
        policies[name] = []
    for c in cases:
        for name, first_model in [('always_fast', FAST), ('always_strong', strong), ('public_cascade', FAST)]:
            retry = name == 'public_cascade' and not c.drafts[first_model].valid
            model = strong if retry else first_model
            passed = c.truth[model]
            policies[name].append(Result(passed, passed * int(not c.has_tests or c.drafts[model].valid),
                                         1 + retry, c.api[first_model] + (c.api[strong] if retry else 0), model))
    if dataset != 'pilot':
        return
    with (WEEK / 'results/pilot_decisions.csv').open(encoding='utf8') as f:
        pure = {(r['task_id'], int(r['run_id'])): r for r in csv.DictReader(f)
                if r['policy'] == 'guarded_pure'}
    policies['w13_pure'] = []
    counts = Counter()
    for c in cases:
        r = pure[c.task_id, c.run_id]
        escalated = bool(r['second'])
        correct = c.truth[r['first']]
        solved = int(r['passed'])
        if r['group'] != c.group or solved != c.truth[r['returned']]:
            raise ValueError('Unmatched pure decision')
        counts['first_passed'] += correct
        counts['any_qwen_passed'] += any(c.truth.values())
        counts['correct_gate'] += escalated != bool(correct)
        counts['missed_failures'] += not correct and not escalated
        counts['unnecessary'] += correct and escalated
        counts['routed_passed'] += solved
        policies['w13_pure'].append(Result(solved, int(r['joint']), int(r['calls']), float(r['api']), r['returned']))
    _write_csv(OUT / f'{dataset}_gate.csv', [dict(dataset=dataset, policy='guarded_pure', n=len(cases),
               **counts, gate_pct=100*counts['correct_gate']/len(cases),
               oracle_coverage_pct=100*counts['routed_passed']/counts['any_qwen_passed'])])


def report(dataset, cases, policies, comparisons, failures, original):
    summary, slices, decisions = [], [], []
    for name, rows in policies.items():
        metrics = _metrics(rows)
        if name in ('quota', 'unranked') and metrics['external_calls'] > len(rows)//20:
            raise ValueError('Exceeded specialist quota')
        summary.append(dict(dataset=dataset, policy=name, **metrics))
        print(dataset, name, metrics['passed'], '/', len(rows), 'external', metrics['external_calls'],
              'Qwen subtotal', round(metrics['qwen_usd_1k'], 4), flush=True)
        for kind in sorted({c.task_type for c in cases}):
            subset = [r for r, c in zip(rows, cases) if c.task_type == kind]
            slices.append(dict(dataset=dataset, policy=name, task_type=kind, **_metrics(subset)))
        for i, (c, r) in enumerate(zip(cases, rows)):
            if name not in ('w13_local', 'w13_max') and r == policies['w13_local'][i]:
                continue
            decisions.append(dict(policy=name, task_id=c.task_id, run_id=c.run_id, group=c.group,
                                  first=original[i]['first'], trigger=failures[i].cause if i in failures else '',
                                  action=r.action, passed=r.passed, joint=r.joint, calls=r.calls,
                                  external=r.external, qwen_usd=r.qwen))
    _write_csv(OUT / f'{dataset}_summary.csv', summary)
    _write_csv(OUT / f'{dataset}_slices.csv', slices)
    _write_csv(OUT / f'{dataset}_decisions.csv', decisions)
    _compare(dataset, cases, policies, comparisons)


def evaluate(dataset, cases, sandbox, pool, *, local_only=False):
    start = perf_counter()
    root = ROOT if dataset == 'pilot' else MAIN
    tasks = {t['task_id']: t for t in map(json.loads, _frozen(root / 'tasks.jsonl'))}
    original, policies = controls(dataset, cases)
    failures, attempts = _public_plan(cases, tasks, original, pool)
    quota = allocate(failures, len(cases))
    unranked = allocate(failures, len(cases), ranked=False)
    program = {i for i, e in failures.items() if e.kind == 'program'}
    if {i for i, r in enumerate(policies['w13_max']) if r.external} != set(failures) - program:
        raise ValueError('First-stage public eligibility differs from frozen control')
    if not local_only:
        from .week14_program import ProgramGrader
        grader = ProgramGrader(sandbox)
        extended = ProgramGrader(sandbox, extended=True)
        ready = _program_plan(cases, tasks, failures, grader, json.loads(ANSWERS.read_text(encoding='utf8')))
    # Choices frozen. No new private verdict above this line.
    results = list(policies['w13_local'])
    literals = []
    for i, (answer, probes) in attempts.items():
        c, base = cases[i], original[i]
        verdict = 'abstain'
        if answer:
            passed, verdict = _grade(tasks[c.task_id], answer, pool)
            results[i] = Result(passed, passed, 1, c.api[base['first']], 'witness')
        literals.append(dict(task_id=c.task_id, run_id=c.run_id, attempts=probes, answer=answer,
                             method=verdict, passed=results[i].passed, reference=policies['w13_local'][i].passed))
    _write_csv(OUT / f'{dataset}_witness.csv', literals)
    policies['witness'] = results
    comparisons = {'witness': ('w13_local',)}
    if dataset == 'pilot':
        paired = checkpoints(tasks)
        for policy in ('checkpoint16', 'adaptive', 'checkpoint24'):
            rows = list(results)
            for i in program:
                c, row = cases[i], original[i]
                cap = (second_model_budget(failures[i].cause) if policy == 'adaptive'
                       else HIGH if policy == 'checkpoint24' else LOW)
                checkpoint = paired[c.task_id, c.run_id, cap]
                rows[i] = _budget_result(checkpoint, c.api[row['first']], c.drafts[EXPERT].prompt_tokens)
            policies[policy] = rows
        comparisons.update(checkpoint16=('w13_local',), adaptive=('w13_local', 'checkpoint16', 'checkpoint24'),
                           checkpoint24=('checkpoint16',))
    if not local_only:
        trace = []
        external, sensitivity = {}, {}
        for i, event in failures.items():
            if event.kind == 'repair':
                external[i] = policies['w13_max'][i]
                continue
            c, row = cases[i], original[i]
            code, public = ready[event.prompt_hash]
            if public == 'pass':
                status = grader.score(code, tuple(tasks[c.task_id]['tests']))
                outcome = int(status == 'pass')
                action = 'program_expert'
            else:
                status = 'keep_first'
                outcome = c.truth[row['first']]
                action = 'keep_first'
            external[i] = Result(outcome, int(outcome and public == 'pass'), 2, c.api[row['first']], action, 1)
            # Recheck archived successful answers with the same sandbox. Controls
            # retain their original score even if the stricter environment times out.
            control = policies['w13_local'][i]
            recheck = (grader.score(c.drafts[row['returned']].code, tuple(tasks[c.task_id]['tests']))
                       if control.passed else '')
            # Secondary sensitivity only. Never use a private timeout at inference.
            tests = tuple(tasks[c.task_id]['tests'])
            more = extended.score(code, tests) if status == 'trap' else status
            recheck_more = (extended.score(c.drafts[row['returned']].code, tests)
                            if recheck == 'trap' else recheck)
            if status == 'trap':
                accepted = int(more == 'pass')
                sensitivity[i] = Result(accepted, accepted, 2, external[i].qwen, action, 1)
            trace.append(dict(task_id=c.task_id, run_id=c.run_id, request_sha256=event.prompt_hash,
                              cause=event.cause, quota=int(i in quota), public=public, full=status,
                              passed=outcome, reference=control.passed, reference_wasi=recheck,
                              oracle=int(any(c.truth.values())), extended=more, reference_extended=recheck_more))
        _write_csv(OUT / f'{dataset}_program.csv', trace)
        for name, selected in [('unranked', unranked), ('quota', quota), ('program_only', program),
                               ('max_no_witness', failures), ('max', failures)]:
            rows = list(policies['w13_local'] if name == 'max_no_witness' else results)
            for i in selected:
                rows[i] = external[i]
            policies[name] = rows
        for policy, selection in [('max', failures), ('quota', quota)]:
            extended_rows = list(policies[policy])
            for i, rescore in sensitivity.items():
                if i in selection:
                    extended_rows[i] = rescore
            policies[policy + '_extended'] = extended_rows
            comparisons[policy + '_extended'] = (policy, 'w13_max')
        comparisons.update(quota=('w13_local', 'w13_max', 'unranked'), program_only=('w13_local',),
                           max_no_witness=('w13_max',), max=('w13_max', 'quota', 'max_no_witness'))
    _model_audit(dataset, cases, policies)
    comparisons['quota' if not local_only else 'witness'] += tuple(
        name for name in ('w13_pure', 'always_fast', 'always_strong', 'public_cascade') if name in policies)
    report(dataset, cases, policies, comparisons, failures, original)
    manifest = dict(seconds=perf_counter()-start, wasi=DIGEST, quota=len(quota),
                    answers_sha256=None if local_only else _hash(ANSWERS),
                    triggers=dict(Counter(e.kind + ':' + e.cause for e in failures.values())),
                    controls={str(path): digest for path, digest in FROZEN.items()})
    (OUT / f'{dataset}_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-only', action='store_true')
    parser.add_argument('--local-only', action='store_true', help='Skip new program specialist comparisons')
    args = parser.parse_args()
    for path, digest in FROZEN.items():
        if _hash(path) != digest:
            raise ValueError(f'Changed reference: {path}')
    if not args.local_only and _hash(ANSWERS) != ANSWER_SHA:
        raise ValueError('Changed program specialist responses')
    OUT.mkdir(parents=True, exist_ok=True)
    run_archives(lambda *inputs: evaluate(*inputs, local_only=args.local_only), args.pilot_only)


if __name__ == '__main__':
    main()
