"""Post-pilot experiment. Run after pipeline.week12 from the repository root:
uv run --no-project --with numpy --with scikit-learn --with pydantic-monty==1.7.0 python -B -m pipeline.week12_hybrid

Only the offline grader needs Monty. The router uses the standard library and Week 12 types.
"""
from __future__ import annotations

import ast
from collections import defaultdict
import csv
import json
from statistics import fmean
from time import perf_counter, perf_counter_ns

from pydantic_monty import Monty, MontyRuntimeError, MontySyntaxError
from threadpoolctl import threadpool_limits

from .week12 import OUT, RESULTS, replay_one
from .week12_contract import route_models
from .week12_data import MAIN, ROOT, _frozen, archived, group_key, load_cases, public_request
from .week12_literal import solve_literal
from .week12_policy import EXPERT
from .week12_report import _paired, _write_csv

DEST = OUT / 'results_hybrid'
LIMITS = {'max_memory': 2_000_000, 'max_recursion_depth': 40, 'max_feed_duration_secs': 0.25}


def _grade(task, answer, pool):
    """Independent scorer, after routing. Never feed an answer's source to a runtime."""
    stmt, = ast.parse(answer).body
    target, = stmt.targets
    value = ast.literal_eval(stmt.value)
    test = ast.parse(task['tests'][0])
    check = test.body[-1]
    if not isinstance(check, ast.Assert) or not isinstance(check.test.ops[0], ast.Eq):
        raise ValueError('Unknown literal grading contract')
    expected = ast.literal_eval(check.test.comparators[0])
    if task['dataset'] == 'cruxeval_o':
        return int(target.id == 'ANSWER' and value == expected), 'literal'
    if task['dataset'] != 'cruxeval_i' or target.id != 'ARGS':
        raise ValueError('Mismatched input/output contract')
    # Only the frozen benchmark function is evaluated, with data-only arguments.
    fn, = (n for n in test.body if isinstance(n, ast.FunctionDef) and n.name == 'f')
    expanded = isinstance(check.test.left.args[0], ast.Starred)
    if expanded and not isinstance(value, tuple):
        return 0, 'arity'
    args = value if expanded else (value,)
    call = ', '.join(f'arg_{i}' for i in range(len(args)))
    inputs = {f'arg_{i}': x for i, x in enumerate(args)}
    try:
        with pool.checkout(limits=LIMITS) as session:
            actual = session.feed_run(f'{ast.unparse(fn)}\nf({call})', inputs=inputs)
        return int(actual == expected), 'monty'
    except (MontyRuntimeError, MontySyntaxError) as exc:
        # No second chance after seeing the grader. Charge all unverified results as failures.
        return 0, type(exc).__name__


def _controls(dataset, tasks, repeats):
    controls = {k: {} for k in ('v2', 'legacy', 'expert', 'v0')}
    with (RESULTS / f'{dataset}_decisions.csv').open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            if row['policy'] not in controls:
                continue
            tid, index = row['task_id'], int(row['run_id'])
            dest = controls[row['policy']]
            if ((tid, index) in dest or index not in range(repeats)
                    or group_key(tasks[tid]) != row['group']):
                raise ValueError('Unmatched baseline row')
            for key in ('passed', 'api', 'gpu'):
                if row[key] != '':
                    row[key] = float(row[key])
            dest[tid, index] = row
    if any(len(rows) != repeats * len(tasks) for rows in controls.values()):
        raise ValueError('Incomplete controls')
    if sum(r['passed'] for r in controls['v2'].values()) != (462 if dataset == 'pilot' else 5371):
        raise ValueError('Unexpected V2 score')
    return controls


def _tools(tasks, pool):
    attempts = {}
    for tid, task in tasks.items():
        request = public_request(task)
        if request.kind != 'literal':
            continue
        start = perf_counter_ns()
        answer = solve_literal(request.prompt)
        micros = (perf_counter_ns() - start) / 1000
        verdict, method = _grade(task, answer, pool) if answer else ('', 'abstain')
        attempts[tid] = dict(task_id=tid, answer=answer or '', grader=method,
                             passed=verdict, tool_us=micros)
    return attempts


def _apply(base, attempts):
    result = []
    for r in base:
        tool = attempts.get(r['task_id'])
        if tool and tool['answer']:
            result.append(dict(task_id=r['task_id'], group=r['group'], task_type=r['task_type'],
                               run_id=r['run_id'], first='', second='', returned='literal_tool',
                               passed=tool['passed'], api=0., gpu=0.))
        else:
            result.append(r)
    return result


def _pilot(tasks, attempts, policies):
    cases, digest = load_cases(ROOT, archived())
    if digest != json.loads((RESULTS / 'manifest.json').read_text())['pilot_raw']:
        raise ValueError('Pilot raw candidates changed')
    by_key = {(c.task_id, c.run_id): c for c in cases}
    if set(tasks) != {c.task_id for c in cases}:
        raise ValueError('Unexpected pilot task set')

    def replay(shift=0, no_list=False, **opts):
        def policy(case, get):
            return route_models(case.request, get, **opts)
        out = []
        for case in cases:
            other = by_key[case.task_id, (case.run_id + shift) % 3]
            if no_list:
                case = case.restricted(no_list=True)
                other = other.restricted(no_list=True)
            out.append(replay_one(case, policy, EXPERT, 'pure', other))
        return out

    policies['repair_only'] = replay(binding=False)
    policies['binding_only'] = replay(repair=False)
    policies['pure'] = replay()
    policies['tool_only_change'] = _apply(policies['v2'], attempts)
    policies['hybrid'] = _apply(policies['pure'], attempts)
    policies['hybrid_no_list'] = _apply(replay(no_list=True), attempts)
    pairings = []
    for shift in range(3):
        pure = replay(shift) if shift else policies['pure']
        for label, rows in [('pure', pure), ('hybrid', _apply(pure, attempts))]:
            pairings.append(dict(policy=label, second_shift=shift, passed=sum(r['passed'] for r in rows),
                                 accuracy_pct=100 * fmean(r['passed'] for r in rows),
                                 api_usd_1k=1000 * fmean(r['api'] for r in rows)))
    _write_csv(DEST / 'pairings.csv', pairings)


def _evaluate(dataset, tasks, repeats, pool):
    controls = _controls(dataset, tasks, repeats)
    attempts = _tools(tasks, pool)
    _write_csv(DEST / f'{dataset}_tools.csv', list(attempts.values()))
    policies = {k: [rows[tid, i] for tid in tasks for i in range(repeats)] for k, rows in controls.items()}
    if dataset == 'pilot':
        _pilot(tasks, attempts, policies)
    else:
        # No Original/Thinking modes in this pool. Hold every non-tool decision fixed.
        policies['hybrid'] = _apply(policies['v2'], attempts)
    baseline = policies['v2']
    summary, slices, decisions = [], [], []
    for label, rows in policies.items():
        by_type = defaultdict(list)
        for r, b in zip(rows, baseline, strict=True):
            if (r['task_id'], int(r['run_id']), r['group']) != (b['task_id'], int(b['run_id']), b['group']):
                raise ValueError('Misaligned replay')
            by_type[r['task_type']].append((r, b))
            if label in ('pure', 'hybrid'):
                decisions.append(dict(policy=label, **{k: r[k] for k in (
                    'task_id', 'group', 'run_id', 'task_type', 'first', 'second', 'returned', 'passed', 'api', 'gpu')}))
        for kind, pairs in by_type.items():
            slices.append(dict(dataset=dataset, policy=label, task_type=kind, n=len(pairs),
                               passed=sum(r['passed'] for r, _ in pairs),
                               delta_passed=sum(r['passed'] - b['passed'] for r, b in pairs)))
        calls = [int(bool(r['first'])) + int(bool(r['second'])) for r in rows]
        summary.append(dict(dataset=dataset, policy=label, n=len(rows), passed=sum(r['passed'] for r in rows),
                            accuracy_pct=100 * fmean(r['passed'] for r in rows),
                            api_usd_1k=1000 * fmean(r['api'] for r in rows),
                            gpu_usd_1k='' if label == 'legacy' else 1000 * fmean(r['gpu'] for r in rows),
                            mean_llm_calls='' if label == 'legacy' else fmean(calls),
                            max_llm_calls='' if label == 'legacy' else max(calls)))
    paired = _paired(dataset, {k: v for k, v in policies.items() if k in (*controls, 'pure', 'hybrid')}, 'hybrid')
    if 'pure' in policies:
        paired.extend(_paired(dataset, {k: policies[k] for k in ('pure', 'v2', 'legacy')}, 'pure'))
    _write_csv(DEST / f'{dataset}_decisions.csv', decisions)
    solved = [x for x in attempts.values() if x['answer']]
    print(dataset, len(tasks), 'tasks, tools:', len(solved), '/', len(attempts),
          'graded correct:', sum(x['passed'] for x in solved), 'mean tool us:', round(fmean(x['tool_us'] for x in attempts.values())))
    for row in summary:
        print(row['policy'], round(row['passed'], 3), round(row['accuracy_pct'], 3), round(row['api_usd_1k'], 4))
    return summary, slices, paired


def main():
    start = perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)
    pilot = {t['task_id']: t for t in map(json.loads, _frozen(ROOT / 'tasks.jsonl'))}
    excluded = {group_key(t) for t in pilot.values()}
    transfer = {t['task_id']: t for t in map(json.loads, _frozen(MAIN / 'tasks.jsonl')) if group_key(t) not in excluded}
    if (len(pilot), len(excluded), len(transfer), len({group_key(t) for t in transfer.values()})) != (200, 199, 2095, 1479):
        raise ValueError('Unexpected pool sizes')
    with Monty(max_processes=1) as pool, threadpool_limits(limits=2):
        a = _evaluate('pilot', pilot, 3, pool)
        b = _evaluate('transfer', transfer, 5, pool)
    for name, first, second in zip(('summary', 'slices', 'paired'), a, b, strict=True):
        _write_csv(DEST / f'{name}.csv', first + second)
    print('Elapsed seconds:', round(perf_counter() - start, 2))


if __name__ == '__main__':
    main()
