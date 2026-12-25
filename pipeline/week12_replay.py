"""Week 12 exploratory replay. Reads saved verdicts, never executes generated code.

Run from the repository root: python -m pipeline.week12_replay
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import quantiles
from time import perf_counter

ROOT = Path('runs/week9/pilot_200x3x7')
OUT = Path('weeks/week12_lightweight_routing/results')
ARCHIVE = Path('runs/week9/kaggle_200only_out/out_turbo/week10_200x3x7/veridart')
FAST = 'qwen3-4b'  # Instruct-2507, without thinking
THINK = 'qwen3-4b-original-think'
EXPERT = 'qwen3-8b-think'
# Identical to the balanced API scenario, USD per million input/output tokens.
RATES = {FAST: (0.15, 0.45), THINK: (0.15, 0.45), EXPERT: (0.50, 1.50)}
PUBLIC = {'public_tests', 'example_test', 'test_list', 'docstring'}
LITERAL = re.compile(r'\b(?:ARGS|ANSWER)\s*=\s*<value>')
PROGRAM = re.compile(r'standard input|\bstdin\b|class\s+Solution\b|`Solution` class', re.I)


def first_model(request: str, has_tests: bool, literal: bool) -> str:
    if literal:
        return THINK
    if not has_tests:
        return EXPERT
    return THINK if PROGRAM.search(request) else FAST


def choose(task: dict, variant: str) -> str:
    # Only the requested interface and availability of tests are observable here.
    if variant == 'always_8b_think':
        return EXPERT
    request = task['description'] + '\n' + task['signature']
    source = task['metadata']['sample_source']
    has_tests = source in PUBLIC and bool(task['sample_tests'])
    if variant == 'no_test_list' and source == 'test_list':
        has_tests = False
    if variant == 'include_first_inputs' and source == 'first_inputs':
        has_tests = True
    if variant == 'fast_public_only':
        return FAST if has_tests else EXPERT
    literal = variant != 'no_literal' and bool(LITERAL.search(request))
    return first_model(request, has_tests, literal)


def load():
    with (ROOT / 'tasks.jsonl').open(encoding='utf8') as f:
        tasks = [json.loads(line) for line in f]
    ids = {t['task_id'] for t in tasks}
    if len(tasks) != 200 or len(ids) != 200:
        raise ValueError('Expected the complete Week 10 grid of 200 unique tasks')
    runs = {}
    with (ROOT / 'runs.jsonl').open(encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            model = row['model_id']
            key = (row['task_id'], row['run_id'], model)
            if key in runs or row['task_id'] not in ids or row['run_id'] not in range(3):
                raise ValueError(f'Invalid or duplicate outcome: {key}')
            if model in RATES:
                pin, pout = RATES[model]
                row['balanced'] = (pin * row['prompt_tokens'] + pout * row['output_tokens']) / 1e6
            runs[key] = row
    if len(runs) != 4200 or len({k[2] for k in runs}) != 7:
        raise ValueError('Incomplete Week 10 model grid')
    return tasks, runs


def replay(tasks, runs, variant='contract', shift=0):
    for task in tasks:
        tid = task['task_id']
        first = choose(task, variant)
        for i in range(3):
            draft = runs[tid, i, first]
            escalate = (first != EXPERT and variant != 'no_fallback'
                        and not (draft['compile_ok'] and draft['sample_tests_ok']))
            # A shifted pairing changes only the second draw, not the first-stage decision.
            final = runs[tid, (i + shift) % 3, EXPERT] if escalate else draft
            baseline = runs[tid, i, EXPERT]
            # Hidden results are read only after selection. Always charge the draft.
            yield dict(task_id=tid, group=task['metadata'].get('group') or tid, run_id=i,
                       task_type=task['task_type'], first=first, fallback=int(escalate),
                       passed=int(final['full_tests_ok']), reference=int(baseline['full_tests_ok']),
                       api=draft['balanced'] + (final['balanced'] if escalate else 0),
                       gpu=draft['cost_usd'] + (final['cost_usd'] if escalate else 0))


def summarize(label, rows):
    n = len(rows)
    passed = sum(r['passed'] for r in rows)
    escalations = sum(r['fallback'] for r in rows)
    return dict(policy=label, runs=n, passed=passed, accuracy_pct=round(100 * passed / n, 4),
                calls=n + escalations, rescues=sum(r['passed'] > r['reference'] for r in rows),
                harms=sum(r['passed'] < r['reference'] for r in rows),
                balanced_usd_1k=round(1000 * sum(r['api'] for r in rows) / n, 6),
                gpu_usd_1k=round(1000 * sum(r['gpu'] for r in rows) / n, 6))


def archived_rates(scenario, expected_passes, expected_cost):
    # Multiple Kaggle exports exist. Only this one matches the published leaderboard.
    path = ARCHIVE / scenario / f'week9_veridart_per_task_{scenario}.csv'
    with path.open(encoding='utf8') as f:
        rows = [r for r in csv.DictReader(f)
                if r['split'] == 'cv' and r['policy'] == 'veridart_pure_g0.02']
    by_id = {r['task_id']: float(r['pass_rate']) for r in rows}
    cost = sum(float(r['mean_cost']) for r in rows) * 5
    if (len(rows) != 200 or len(by_id) != 200 or round(3 * sum(by_id.values())) != expected_passes
            or round(cost, 6) != expected_cost):
        raise ValueError(f'Archive does not reproduce the published {scenario} baseline')
    return by_id


def paired_interval(rows, rates=None):
    # Resample source problems, retaining sibling tasks and all three repetitions.
    groups = defaultdict(list)
    for row in rows:
        reference = rates[row['task_id']] if rates is not None else row['reference']
        groups[row['group']].append(row['passed'] - reference)
    totals = [(sum(v), len(v)) for _, v in sorted(groups.items())]
    rng = random.Random(42)
    estimates = []
    for _ in range(5000):
        gains, sizes = zip(*rng.choices(totals, k=len(totals)))
        estimates.append(100 * sum(gains) / sum(sizes))
    q = quantiles(estimates, n=1000, method='inclusive')
    delta = 100 * sum(gain for gain, _ in totals) / len(rows)
    return dict(groups=len(totals), delta_pp=round(delta, 3),
                low_pp=round(q[24], 3), high_pp=round(q[974], 3))


def save(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    start = perf_counter()
    tasks, runs = load()
    records = list(replay(tasks, runs))
    variants = ['always_8b_think', 'fast_public_only', 'no_fallback', 'contract',
                'no_literal', 'no_test_list', 'include_first_inputs']
    results = [summarize(v, list(replay(tasks, runs, v))) for v in variants]
    for shift in (1, 2):
        results.append(summarize(f'fallback_shift_{shift}', list(replay(tasks, runs, shift=shift))))
    for kind in sorted({r['task_type'] for r in records}):
        results.append(summarize(f'contract:{kind}', [r for r in records if r['task_type'] == kind]))
    comparisons = []
    for name, rates in (
        ('always_8b_think', None),
        ('veridart_balanced_g0.02', archived_rates('api_scale_1x_3x_10x', 458, 5.409149)),
        ('veridart_gpu_g0.02', archived_rates('gpu', 450, 5.864908)),
    ):
        comparisons.append(dict(baseline=name, **paired_interval(records, rates)))
    OUT.mkdir(parents=True, exist_ok=True)
    save('replay.csv', results)
    save('decisions.csv', records)
    save('paired.csv', comparisons)
    for row in comparisons:
        print(row)
    print(f'CPU replay including JSON, bootstrap and CSV: {perf_counter() - start:.3f} s')


if __name__ == '__main__':
    main()
