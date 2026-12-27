"""CPU replay on the historical pilot and the already-inspected MCI grid."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json

from .prompts import extract_code, render_prompt
from .week12_data import Case, ROOT, archived, load_cases, public_draft, public_request
from .week12_policy import EXPERT, FAST, PLAIN, Request
from .week12_report import _paired, _write_csv
from .week15 import OUT, replay
from .week15_cascade import Cascade
from .week15_grid import MODES, _digest, _load, _meta, _path, manifest, profiles, tasks
from .week15_service import Completion

RESULTS = OUT / 'cascade'


def grid_cases():
    sample = tasks()
    frozen = json.loads((OUT / 'holdout_manifest.json').read_text('utf8'))
    report = json.loads((OUT / 'holdout_report.json').read_text('utf8'))
    run = _digest(frozen)
    if manifest(sample) != frozen or report['summary']['run'] != run:
        raise ValueError('Changed MCI inputs')
    general = profiles()['general']
    checked, chat = [], []
    digest = sha256()
    for i, (task, prior) in enumerate(zip(sample, report['decisions'], strict=True)):
        if task.task_id != prior['task'] or set(prior['truth']) != MODES.keys():
            raise ValueError('Mismatched MCI grid')
        req = public_request(task.to_dict())
        drafts, chat_drafts, api = {}, {}, {}
        for m in MODES:
            row = _load(_path(m, i), _meta(m, task, i, run))
            if (not all(type(row[k]) is bool for k in ('full_tests_ok','sample_tests_ok','compile_ok'))
                    or row['full_tests_ok'] != prior['truth'][m]):
                raise ValueError('Changed MCI verdict')
            digest.update(bytes.fromhex(_digest(row)))
            d = public_draft(row, extract_code(row['answer']), True)
            drafts[m] = d
            chat_drafts[m] = Completion(row['answer'], row['finish_reason'], d.prompt_tokens,
                                        d.output_tokens, d.reasoning_tokens).draft()
            rate = 0.50 if m.startswith(PLAIN) else 0.15 if m.startswith(FAST) else 0.05
            api[m] = rate * (d.prompt_tokens + 3*d.output_tokens) / 1e6
        case = Case(task.task_id, task.task_id, 0, 0, task.task_type, task.metadata['sample_source'],
                    req, drafts, prior['truth'], api, dict.fromkeys(MODES, 0.))
        control = replay(case, general)
        ref = prior['profiles']['general']
        if ([x for x in (control['first'], control['second']) if x] != ref['calls']
                or control['returned'] != ref['returned'] or control['passed'] != ref['passed']):
            raise ValueError('General control drift')
        checked.append(case)
        chat.append(replace(case, request=Request.parse(render_prompt(task), False), drafts=chat_drafts))
    return checked, chat, digest.hexdigest()


def compare(name, cases):
    policy = Cascade()
    baseline, routed = [], []
    for case in cases:
        for dst, allowed in ((baseline, (EXPERT,)), (routed, None)):
            r = replay(case, policy, allowed=allowed)
            r['gpu'] = None  # MCI has no dollar bill. Compare actual output tokens instead.
            r['output_tokens'] = sum(case.drafts[m].output_tokens for m in (r['first'], r['second']) if m)
            dst.append(r)
    pair, = _paired(name, {'cascade':routed, '8b_thinking':baseline}, 'cascade')
    for r, b in zip(routed, baseline, strict=True):
        r['expert_passed'] = b['passed']
        r['expert_output_tokens'] = b['output_tokens']
    _write_csv(RESULTS / f'{name}.csv', routed)
    return dict(n=len(cases), groups=pair['groups'], expert=sum(r['passed'] for r in baseline),
                first_passed=sum(r['first_passed'] for r in routed), passed=sum(r['passed'] for r in routed),
                joint=sum(r['joint'] for r in routed), oracle=sum(r['oracle'] for r in routed),
                wins=sum(r['passed'] > r['expert_passed'] for r in routed),
                losses=sum(r['passed'] < r['expert_passed'] for r in routed),
                delta_pp=pair['delta_accuracy_pp'], ci95_pp=[pair['ci_low_accuracy_pp'],pair['ci_high_accuracy_pp']],
                calls=sum(r['calls'] for r in routed), first=Counter(r['first'] for r in routed),
                reasons=Counter(r['reason'] for r in routed), output_tokens=sum(r['output_tokens'] for r in routed),
                expert_output_tokens=sum(r['output_tokens'] for r in baseline),
                by_kind=Counter(r['task_type'] for r in routed if r['passed']))


def main():
    pilot, raw = load_cases(ROOT, archived())
    if raw != json.loads((OUT / 'manifest.json').read_text('utf8'))['pilot']['raw']:
        raise ValueError('Changed pilot answers')
    checked, chat, digest = grid_cases()
    RESULTS.mkdir(exist_ok=True)
    report = dict(design='Exploratory post-hoc replay, no independent test. Chat uses the same saved answers '
                         'without access to sample checks. Paired bootstrap by source, 5000 draws, seed 42.',
                  pilot_sha256=raw, grid_sha256=digest, pilot=compare('pilot', pilot),
                  grid=compare('grid', checked), chat=compare('chat', chat))
    text = json.dumps(report, indent=2, allow_nan=False)
    (RESULTS / 'summary.json').write_text(text + '\n', encoding='utf8')
    print(text)


if __name__ == '__main__':
    main()
