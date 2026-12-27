"""Run from the repository root: python -B -m pipeline.week13 [--pilot-only]."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

from pydantic_monty import Monty
from threadpoolctl import threadpool_limits

from .week12 import RESULTS, TRANSFER_MODES
from .week12_contract import route_models
from .week12_data import MAIN, ROOT, _frozen, archived, group_key, load_cases
from .week12_hybrid import DEST as BASE, _tools
from .week12_policy import EXPERT, PLAIN
from .week12_report import _paired, _write_csv
from .week13_policy import Choice, PRICE, RISK, Router, fit
from .week13_verify import metamorphic_status

OUT = Path('weeks/week13_adaptive_routing/results')


def replay(case, draws, router, tools, *, hybrid=True, shift=0, prior=None):
    """Only Request and purchased Draft objects cross the inference boundary."""
    paid = []

    def get(model):
        if len(paid) == 2:
            raise ValueError('Two-call limit exceeded')
        source = case
        if paid:
            # Cross-model primary replay uses the same repetition. A retry
            # always advances, cycling uniformly over the other R-1 draws.
            step = 1 + shift % (len(draws) - 1) if model == paid[0][1] else shift
            source = draws[(case.run_id + step) % len(draws)]
        paid.append((source, model))
        return source.drafts[model]

    if prior is not None:
        choice = router.guard(case.request, prior, get)
    elif router is None:
        answer = route_models(case.request, get)
        choice = Choice(paid[0][1], paid[1][1] if len(paid) == 2 else '', answer != paid[0][1])
    else:
        choice = router.route(case.request, get, hybrid=hybrid)
    if [m for _, m in paid] != [m for m in (choice.first, choice.second) if m]:
        raise ValueError('Unbilled draft')
    if choice.answer:
        tool = tools[case.task_id]
        if paid or choice.answer != tool['answer']:
            raise ValueError('Tool answer does not match independent grading')
        passed = joint = tool['passed']
        selected = ''
    else:
        source, model = paid[int(choice.take_second)]
        passed = source.truth[model]
        joint = int(passed and (not source.has_tests or source.drafts[model].valid))
        selected = source.run_id
    return dict(task_id=case.task_id, group=case.group, run_id=case.run_id, fold=case.fold,
                task_type=case.task_type, first=choice.first, second=choice.second,
                second_run=paid[1][0].run_id if len(paid) == 2 else '', returned=choice.returned,
                selected_run=selected, trigger=choice.state, flags='|'.join(choice.flags),
                passed=passed, joint=joint, calls=len(paid), api=sum(c.api[m] for c, m in paid),
                gpu=sum(c.gpu[m] for c, m in paid))


def baseline(dataset, label, cases):
    with (BASE / f'{dataset}_decisions.csv').open(encoding='utf8') as stream:
        rows = {(r['task_id'], int(r['run_id'])): r for r in csv.DictReader(stream) if r['policy'] == label}
    if len(rows) != len(cases):
        raise ValueError('Incomplete Week 12 reference')
    result = []
    for c in cases:
        r = rows[c.task_id, c.run_id]
        y, model = int(float(r['passed'])), r['returned']
        if r['group'] != c.group or (model != 'literal_tool' and y != c.truth[model]):
            raise ValueError('Reference alignment failed')
        result.append(dict(task_id=c.task_id, group=c.group, task_type=c.task_type, run_id=c.run_id,
                           first=r['first'], second=r['second'], returned=model, passed=y,
                           joint=int(y and (not c.has_tests or model == 'literal_tool' or c.drafts[model].valid)),
                           calls=int(bool(r['first'])) + int(bool(r['second'])), api=float(r['api']), gpu=float(r['gpu'])))
    return result


def guarded(cases, reference, tools, expert):
    """Post-hoc intervention on archived Week 12 *actions*, never on their grades."""
    router = Router(expert, {})
    draws = _draws(cases)
    result = []
    for c, row in zip(cases, reference, strict=True):
        first, second = row['first'], row['second']
        if first:
            if first == second or row['returned'] not in (first, second):
                raise ValueError('Unsupported archived decision')
            prior = Choice(first, second, row['returned'] == second, state='prior')
        else:
            if row['returned'] != 'literal_tool' or not tools[c.task_id]['answer']:
                raise ValueError('Unmatched archived tool call')
            prior = Choice('', state='tool', answer=tools[c.task_id]['answer'])
        decision = replay(c, draws[c.task_id], router, tools, prior=prior)
        if decision['trigger'] != 'flagged' and any(decision[k] != row[k] for k in ('passed', 'api', 'calls')):
            raise ValueError('Unreviewed decision changed')
        result.append(decision)
    return result


def summary(dataset, label, records, reference):
    flips = [a['passed'] - b['passed'] for a, b in zip(records, reference, strict=True)]
    return dict(dataset=dataset, policy=label, n=len(records), passed=sum(r['passed'] for r in records),
                accuracy_pct=100 * fmean(r['passed'] for r in records),
                joint_passed=sum(r['joint'] for r in records), fixes=flips.count(1), harms=flips.count(-1),
                api_usd_1k=1000 * fmean(r['api'] for r in records), gpu_usd_1k=1000 * fmean(r['gpu'] for r in records),
                mean_calls=fmean(r['calls'] for r in records), max_calls=max(r['calls'] for r in records),
                retries=sum(bool(r['first']) and r['first'] == r['second'] for r in records))


def audit(cases, rows, label):
    """Post-selection only. The oracle ignores cost and cannot trigger purchases."""
    counts = defaultdict(lambda: defaultdict(int))
    for c, row in zip(cases, rows, strict=True):
        counters = counts[c.task_type]
        counters['n'] += 1
        if row['first']:
            draft = c.drafts[row['first']]
            if draft.valid:
                counters[metamorphic_status(c.request, draft)] += 1
        if not row['passed']:
            counters['errors'] += 1
            counters['alternative' if any(c.truth.values()) else 'no_candidate'] += 1
            if not row['first']:
                cause = 'tool'
            elif draft.truncated:
                cause = 'cut'
            elif not draft.compile_ok:
                cause = 'syntax'
            elif not draft.valid:
                cause = 'public_failure'
            elif row.get('flags'):
                cause = 'flagged'
            else:
                cause = 'unnoticed'
            counters[cause] += 1
    fields = ('n', 'errors', 'alternative', 'no_candidate', 'cut', 'syntax', 'public_failure',
              'flagged', 'unnoticed', 'tool', 'pass', 'violation', 'abstain')
    return [dict(policy=label, task_type=t, **{k: v[k] for k in fields}) for t, v in sorted(counts.items())]


def _draws(cases):
    by_task = defaultdict(dict)
    for c in cases:
        by_task[c.task_id][c.run_id] = c
    return by_task


def gate_audit(cases, records, label):
    """One vote per task with both successful and failed first draws.

    A binary escalation score's AUROC equals (1 + TPR - FPR) / 2.
    Tool-only answers have no first draft and cannot enter this comparison.
    """
    tasks = defaultdict(lambda: ([], []))
    groups = defaultdict(lambda: ([], []))
    for c, row in zip(cases, records, strict=True):
        if row['first']:
            correct = c.truth[row['first']]
            bought = int(bool(row['second']))
            tasks[c.task_type, c.task_id][correct].append(bought)
            groups[c.task_type][correct].append(bought)
    result = []
    for kind, (failed, passed) in sorted(groups.items()):
        aucs = [(1 + fmean(neg) - fmean(pos)) / 2
                for (task_type, _), (neg, pos) in tasks.items() if task_type == kind and neg and pos]
        result.append(dict(policy=label, task_type=kind, first_failed=len(failed),
                           escalated_failed=sum(failed), first_passed=len(passed),
                           escalated_passed=sum(passed), mixed_tasks=len(aucs),
                           within_task_auc=fmean(aucs) if aucs else '',
                           pooled_auc=(1 + fmean(failed) - fmean(passed)) / 2 if failed and passed else ''))
    return result


def pilot(cases, tools):
    records = defaultdict(list)
    records['week12_pure'] = baseline('pilot', 'pure', cases)
    records['week12_hybrid'] = baseline('pilot', 'hybrid', cases)
    if [sum(r['passed'] for r in rows) for rows in records.values()] != [465, 481]:
        raise ValueError('Unexpected pilot controls')
    table, pairings = [], defaultdict(list)
    limited = [c.restricted(no_list=True) for c in cases]
    draws, limited_draws = _draws(cases), _draws(limited)
    modes = tuple(sorted(cases[0].drafts))
    routers = {}
    for fold in range(5):
        train = [c for c in cases if c.fold != fold]
        held = {c.group for c in cases if c.fold == fold}
        if not held or any(c.group in held for c in train):
            raise ValueError('Outer fold leakage or empty fold')
        model, stats = fit(train, modes)
        table.extend(dict(fold=fold, **r, selected=model.actions[r['state']] == r['model']) for r in stats)
        routers[fold] = {
            'pure': model, 'hybrid': model,
            'fixed_fallback': Router(EXPERT, {}),
            'retry_only': Router(EXPERT, {}, retry_only=True),
            'single_pair': fit(train, modes, paired_only=True)[0],
            'no_risk': fit(train, modes, risk=0)[0],
            'static_only': fit(train, modes, check='static')[0],
            'no_verifier': fit(train, modes, check='off')[0],
            'no_list': fit([c for c in limited if c.fold != fold], modes)[0],
        }
    for i, (case, restricted) in enumerate(zip(cases, limited, strict=True)):
        group = draws[case.task_id]
        for label, policy in routers[case.fold].items():
            if label == 'no_list':
                row = replay(restricted, limited_draws[case.task_id], policy, tools)
                if case.has_tests and row['first']:
                    # Withhold lists at inference, not from the common sensitivity metric.
                    winner = group[row['selected_run']].drafts[row['returned']]
                    row['joint'] = int(row['passed'] and winner.valid)
            else:
                row = replay(case, group, policy, tools, hybrid=label != 'pure')
            records[label].append(row)
        # Equal weighting for every possible second draw, including same-model retries.
        for name, policy in [('week12_pure', None), ('pure', routers[case.fold]['pure'])]:
            base = records[name][i]
            retry = base['second'] == base['first']
            for shift in range(len(group) - int(retry)):
                alt = replay(case, group, policy, tools, hybrid=False, shift=shift)
                if not shift and any(alt[k] != base[k] for k in ('first', 'second', 'returned', 'passed', 'api')):
                    raise ValueError('Primary replay mismatch')
                pairings[case.task_id, case.run_id, name].append(alt)
    _write_csv(OUT / 'action_values.csv', table)
    _write_csv(OUT / 'pairings.csv', [dict(task_id=tid, run_id=rid, policy=name, draws=len(rows),
               pass_rate=fmean(r['passed'] for r in rows), api=fmean(r['api'] for r in rows))
               for (tid, rid, name), rows in pairings.items()])
    router, _ = fit(cases, modes)
    router.save(OUT / 'router.json')
    if Router.load(OUT / 'router.json') != router:
        raise ValueError('Router export changed the policy')
    return records


def evaluate(dataset, cases, records):
    controls = {'pure': 'week12_pure', 'hybrid': 'week12_hybrid',
                'guarded_pure': 'week12_pure', 'guarded_hybrid': 'week12_hybrid'}
    comparisons, summaries, slices, audits, decisions, gates = [], [], [], [], [], []
    for label, rows in records.items():
        ref = controls.get(label, 'week12_hybrid') if not label.startswith('week12') else label
        if any((r['task_id'], r['run_id'], r['group']) != (c.task_id, c.run_id, c.group)
               for r, c in zip(rows, cases, strict=True)):
            raise ValueError('Misaligned decisions')
        data = summary(dataset, label, rows, records[ref])
        summaries.append(dict(data, reference=ref))
        print(dataset, label, data['passed'], '/', len(rows), 'API/1k', round(data['api_usd_1k'], 4),
              'fix/harm', data['fixes'], data['harms'], flush=True)
        if label in controls or label.startswith('week12'):
            audits.extend(audit(cases, rows, label))
            gates.extend(gate_audit(cases, rows, label))
            for kind in sorted({c.task_type for c in cases}):
                selected = [r for r in rows if r['task_type'] == kind]
                reference = [r for r in records[ref] if r['task_type'] == kind]
                slices.append(dict(task_type=kind, **summary(dataset, label, selected, reference)))
        if not label.startswith('week12'):
            decisions.extend(dict(policy=label, **r) for r in rows)
    for label, ref in controls.items():
        if label in records:
            matched = {key: val for key, val in records.items() if key == ref or key == label or
                       (label == 'hybrid' and not key.startswith('week12') and key not in controls)}
            comparisons.extend(_paired(dataset, matched, label))
    for filename, data in [('summary', summaries), ('paired', comparisons), ('slices', slices),
                           ('audit', audits), ('gates', gates), ('decisions', decisions)]:
        _write_csv(OUT / f'{dataset}_{filename}.csv', data)


def run(pilot_only):
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = json.loads((RESULTS / 'manifest.json').read_text(encoding='utf8'))
    small, digest = load_cases(ROOT, archived())
    if digest != hashes['pilot_raw']:
        raise ValueError('Pilot candidates changed')
    tasks = {t['task_id']: t for t in map(json.loads, _frozen(ROOT / 'tasks.jsonl'))}
    with Monty(max_processes=1) as pool:
        tools = _tools(tasks, pool)
    records = pilot(small, tools)
    for label in ('pure', 'hybrid'):
        records['guarded_' + label] = guarded(small, records['week12_' + label], tools, EXPERT)
    evaluate('pilot', small, records)
    metadata = dict(pilot_raw=digest, price=PRICE, risk=RISK, max_calls=2, bootstrap_seed=42,
                    bootstrap_replicates=5000, threads=2, pilot_seconds=perf_counter() - start)
    if not pilot_only:
        # Freeze the reduced menu using pilot outcomes only. No fitting on the large pool.
        transfer, _ = fit(small, TRANSFER_MODES, PLAIN)
        transfer.save(OUT / 'router_non_thinking.json')
        excluded = {c.group for c in small}
        large, digest = load_cases(MAIN, {}, excluded)
        if digest != hashes['transfer_raw'] or any(c.group in excluded for c in large):
            raise ValueError('Transfer contamination or raw candidates changed')
        tasks = {t['task_id']: t for t in map(json.loads, _frozen(MAIN / 'tasks.jsonl'))
                 if group_key(t) not in excluded}
        with Monty(max_processes=1) as pool:
            tools = _tools(tasks, pool)
        draws = _draws(large)
        records = {'week12_hybrid': baseline('transfer', 'hybrid', large)}
        if sum(r['passed'] for r in records['week12_hybrid']) != 5841:
            raise ValueError('Unexpected transfer control')
        for name, router in [('hybrid', transfer), ('fixed_fallback', Router(PLAIN, {}))]:
            records[name] = [replay(c, draws[c.task_id], router, tools) for c in large]
        records['guarded_hybrid'] = guarded(large, records['week12_hybrid'], tools, PLAIN)
        evaluate('transfer', large, records)
        metadata.update(transfer_raw=digest, transfer_seconds=perf_counter() - start - metadata['pilot_seconds'])
    name = 'pilot_manifest.json' if pilot_only else 'manifest.json'
    (OUT / name).write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-only', action='store_true')
    with threadpool_limits(limits=2):
        run(parser.parse_args().pilot_only)
