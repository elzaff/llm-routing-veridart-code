"""Replay Week 11 cap decisions without GPU inference or hidden-test routing.

Run from the project root: python -B -m pipeline.week14_budget
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Literal

from .prompts import extract_code
from .week11_report import _CAPS, _MODELS, _REPEATS, _validate

LOW, HIGH = _CAPS
FIRST, SECOND, _ = _MODELS
CSV = Path('weeks/week11_thinking_budget/per_run.csv')
RAW = Path('runs/week11/raw')
TASKS = RAW.parent / 'tasks.jsonl'
TASKS_SHA = 'ea76d0533ee63bd654d079d0c0406be510030c59e38a7871d28b826c7255e9f1'
OUT = Path('weeks/week14_failure_routing/results')
SEED, BOOTSTRAPS = 42, 5_000
FAILURES = ('truncated', 'syntax', 'public_failure')
Failure = Literal['truncated', 'syntax', 'public_failure']


def second_model_budget(first_failure: Failure) -> int:
    """Use as the fallback call's max output tokens; call only on observed failure."""
    if first_failure not in FAILURES:
        raise ValueError(f'Unknown first failure: {first_failure!r}')
    return HIGH if first_failure == 'truncated' else LOW


def public_evidence(finish, answer, scripts, score):
    """Inspect only the response available at 16k and public sample tests."""
    if not answer.strip() and finish == 'length':
        return 'truncated'
    code = extract_code(answer)
    try:
        if not code.strip():
            raise SyntaxError('empty candidate')
        compile(code, '<candidate>', 'exec')
    except (SyntaxError, ValueError, OverflowError, RecursionError):
        return 'truncated' if finish == 'length' else 'syntax'
    verdict = score(code, scripts) if scripts else 'incomplete'
    if finish == 'length':
        return 'prefix_public_pass' if verdict == 'pass' else 'truncated'
    return {'pass': 'public_pass', 'failed': 'public_failure'}.get(verdict, 'unverified')


@dataclass(frozen=True, slots=True)
class Plan:
    first_cap: int
    second_cap: int | None = None
    failure: str = ''
    resumed: bool = False


def plan(evidence, high_finish, *, resume=False, fallback=None):
    """Choose caps before scoring. Only observe the high stream after buying it."""
    first_cap = LOW
    failure = evidence if evidence in FAILURES else ''
    if resume and failure == 'truncated':
        first_cap = HIGH
        # A stopped continuation is returned unchecked. Never read its answer or grade.
        if fallback is None or high_finish() != 'length':
            failure = ''
    return Plan(first_cap, fallback(failure) if failure and fallback else None, failure, first_cap == HIGH)


def _frozen_runs(path):
    data = path.read_bytes().replace(b'\r\n', b'\n')
    rows = list(csv.DictReader(data.decode('utf8').splitlines()))
    for row in rows:
        for field in ('run_id', 'seed', 'max_tokens', 'output_tokens', 'reasoning_tokens'):
            row[field] = int(row[field])
        for field in ('seconds', 'wall_seconds', 'peak_vram_mib'):
            row[field] = float(row[field])
        row['full_tests_ok'] = {'True': True, 'False': False}[row['full_tests_ok']]
    runs, tasks, versions = _validate(rows)
    for task, rep in product(tasks, _REPEATS):
        if len({runs[m, task, rep, LOW]['seed'] for m in _MODELS}) != 1:
            raise ValueError(f'Week 11 model streams disagree on seed for {task} repeat {rep}')
    return runs, tasks, versions, sha256(data).hexdigest()


def _prefix_evidence(runs, tasks, models, raw, scripts, score):
    result = {}
    digest = sha256()
    for model, task, rep in product(models, tasks, _REPEATS):
        low = runs[model, task, rep, LOW]
        path = raw / model / f"{low['seed']}.json"
        contents = path.read_bytes().replace(b'\r\n', b'\n')
        prefix = json.loads(contents)['rows'][0]
        if any(prefix[k] != low[k] for k in low.keys() - {'full_tests_ok'}):
            raise ValueError(f'Week 11 low-cap evidence does not match frozen row: {path}')
        # Hash only observable inputs: never project a 24k answer or archived verdict.
        digest.update(json.dumps([model, task, rep, prefix['answer']], ensure_ascii=True).encode())
        result[model, task, rep] = public_evidence(low['finish_reason'], prefix['answer'], scripts[task], score)
    return result, digest.hexdigest()


def _truncation_evidence(runs, tasks):
    return {(m, t, r): 'truncated' if runs[m, t, r, LOW]['finish_reason'] == 'length' else 'unverified'
            for m, t, r in product(_MODELS, tasks, _REPEATS)}


def _public_inputs(runs, tasks):
    models = [m for m in _MODELS if (RAW / m).is_dir()]
    if not models:
        return {}, None
    from .week13_wasi import BINARY, Sandbox
    from .week14_program import ProgramGrader

    # Sandbox otherwise downloads WASI on demand; this experiment is offline.
    if not BINARY.is_file():
        raise FileNotFoundError(f'Install the pinned local WASI binary at {BINARY} before public replay')
    data = TASKS.read_bytes().replace(b'\r\n', b'\n')
    if sha256(data).hexdigest() != TASKS_SHA:
        raise ValueError('Week 11 task manifest differs from frozen generation input')
    scripts = {row['task_id']: tuple(row['sample_tests']) if row['metadata']['sample_source'] == 'public_tests' else ()
               for row in map(json.loads, data.splitlines())}
    if scripts.keys() != set(tasks):
        raise ValueError('Week 11 task and result IDs differ')
    return _prefix_evidence(runs, tasks, models, RAW, scripts, ProgramGrader(Sandbox()).score)


# Totals for a bootstrap cluster: all repeats of one task, paired across policies.
FIELDS = ('passed', 'calls', 'allocated_tokens', 'output_tokens', 'active_seconds', 'wall_seconds',
          'truncated', 'resumed', 'high_fallbacks')


def _measure(choice, first, second):
    final = second if second is not None else first
    return (
        int(final['full_tests_ok']), 1 + int(second is not None), choice.first_cap + (choice.second_cap or 0),
        first['output_tokens'] + (second['output_tokens'] if second else 0),
        first['seconds'] + (second['seconds'] if second else 0),
        first['wall_seconds'] + (second['wall_seconds'] if second else 0),
        int(final['finish_reason'] == 'length'), int(choice.resumed),
        int(choice.second_cap == HIGH),
    )


def _replay(runs, tasks, first, second, evidence, policy, trace=None):
    clusters = []
    for task in tasks:
        repeats = []
        for rep in _REPEATS:
            observed = evidence[first, task, rep]
            choice = policy(observed, lambda: runs[first, task, rep, HIGH]['finish_reason'])
            # Read grades and bill only after model/cap decisions are final.
            a = runs[first, task, rep, choice.first_cap]
            b = runs[second, task, rep, choice.second_cap] if choice.second_cap is not None else None
            metrics = _measure(choice, a, b)
            if trace is not None:
                trace.append(dict(task_id=task, run_id=rep, first_evidence=observed, first_cap=choice.first_cap,
                                  fallback_trigger=choice.failure if b is not None else '',
                                  second_cap=choice.second_cap, **dict(zip(FIELDS, metrics))))
            repeats.append(metrics)
        clusters.append(tuple(map(sum, zip(*repeats))))
    return clusters


def _fixed(cap):
    return lambda *_: Plan(cap)


def _cascade(resume, fallback):
    return lambda evidence, high_finish: plan(evidence, high_finish, resume=resume, fallback=fallback)


def _summary(totals, n):
    passed, calls, allocated, tokens, active, wall, trunc, _, _ = totals
    return dict(accuracy=passed / n, truncation_rate=trunc / n, fallback_rate=(calls - n) / n,
                mean_allocated_tokens=allocated / n, mean_active_seconds=active / n,
                output_tokens_per_active_second=tokens / active, output_tokens_per_wall_second=tokens / wall,
                active_seconds_per_pass=active / passed if passed else None)


def _matched(target, low, high, field):
    import numpy as np

    available = high[..., field] - low[..., field]
    weight = np.divide(target[..., field] - low[..., field], available,
                       out=np.zeros_like(available), where=available != 0).clip(0, 1)
    return low + weight[..., None] * (high - low), weight


def _compare(target, control, n, control_mix=None):
    import numpy as np

    result = {'control_high_weight': float(control_mix[0]) if control_mix is not None else None}
    for field, scale, metric in ((0, 100, 'accuracy_pp'), (2, 1, 'allocated_tokens_per_request'),
                                 (3, 1, 'output_tokens_per_request'), (4, 1, 'active_seconds_per_request'),
                                 (6, 100, 'truncation_pp')):
        delta = (target[:, field] - control[:, field]) * (scale / n)
        lo, hi = np.percentile(delta[1:], (2.5, 97.5))
        result.update({f'delta_{metric}': float(delta[0]), f'low_{metric}': float(lo), f'high_{metric}': float(hi)})
    return result


def analyze(runs, tasks, prefixes):
    import numpy as np

    n = len(tasks) * len(_REPEATS)
    # Same sampled task counts for every variant; all reps/models travel together.
    rng = np.random.default_rng(SEED)
    counts = np.vstack((np.ones(len(tasks)), rng.multinomial(len(tasks),
                       np.full(len(tasks), 1 / len(tasks)), size=BOOTSTRAPS)))
    truncation = _truncation_evidence(runs, tasks)
    summaries, comparisons, trace = [], [], []
    for source, evidence in (('truncation_only', truncation), ('public_prefix', prefixes)):
        for first in (m for m in _MODELS if (m, tasks[0], _REPEATS[0]) in evidence):
            for mode, second in [('single_model', '')] + [(mode, m) for mode, m in product(
                    ('fallback', 'resume_then_fallback'), _MODELS) if m != first]:
                group = dict(evidence=source, first_model=first, second_model=second, mode=mode)
                if second:
                    resume = mode == 'resume_then_fallback'
                    policies = {'fixed_16k': _cascade(resume, lambda _: LOW),
                                'fixed_24k': _cascade(resume, lambda _: HIGH),
                                'adaptive': _cascade(resume, second_model_budget)}
                else:
                    policies = {'fixed_16k': _fixed(LOW), 'fixed_24k': _fixed(HIGH),
                                'adaptive': _cascade(True, None)}
                measured = {}
                for name, policy in policies.items():
                    rows = [] if name == 'adaptive' else None
                    totals = counts @ np.asarray(_replay(runs, tasks, first, second, evidence, policy, rows))
                    if rows is not None:
                        trace.extend({**group, **row} for row in rows)
                    measured[name] = totals
                adaptive, low, high = (measured[k] for k in ('adaptive', 'fixed_16k', 'fixed_24k'))
                variants = [(name, series, None) for name, series in measured.items()]
                for control, field in (('nominal_cap_matched', 2), ('active_time_matched', 4)):
                    series, mix = _matched(adaptive, low, high, field)
                    variants.append((control, series, mix))
                for name, series, mix in variants:
                    total = series[0].tolist()
                    summaries.append(dict(**group, policy=name, tasks=len(tasks), runs=n,
                                          **dict(zip(FIELDS, total)), **_summary(total, n)))
                    if name != 'adaptive':
                        comparisons.append(dict(**group, reference=name, **_compare(adaptive, series, n, mix)))
    return summaries, comparisons, trace


def _save(path, rows):
    f = NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False,
                           mode='w', newline='', encoding='utf8')
    tmp = Path(f.name)
    try:
        with f:
            if path.suffix == '.csv':
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            else:
                json.dump(rows, f, indent=2, allow_nan=False)
                f.write('\n')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    start = perf_counter()
    runs, tasks, versions, digest = _frozen_runs(CSV)
    prefixes, prefix_digest = _public_inputs(runs, tasks)
    summaries, comparisons, trace = analyze(runs, tasks, prefixes)
    coverage = {m: sum(key[0] == m for key in prefixes) for m in _MODELS}
    metadata = dict(
        week11_csv=str(CSV), week11_csv_sha256=digest, observable_prefix_sha256=prefix_digest,
        public_task_manifest_sha256=TASKS_SHA if prefixes else None, public_prefix_runs=coverage,
        model_versions=versions, tasks=len(tasks), repeats=len(_REPEATS), paired_streams=len(runs) // 2,
        caps=[LOW, HIGH], max_model_calls=2, bootstrap=dict(unit='task', draws=BOOTSTRAPS, seed=SEED,
                                                          percentiles=[2.5, 97.5]),
        second_cap={failure: second_model_budget(failure) for failure in FAILURES},
        modes={
            'single_model': 'Resume the same stream on low-cap truncation unless the prefix passes public tests.',
            'fallback': 'Keep the first cap at 16k; on observable failure call a different model.',
            'resume_then_fallback': 'Continue one stream on truncation; if it still truncates, or the 16k '
                                    'completion fails syntax/public tests, call a different model.'},
        primary=dict(evidence='public_prefix', first_model=FIRST, second_model=SECOND, mode='fallback'),
        notes=[
            '24k answer text is never inspected. Its termination state is available only after continuing;',
            'full-test verdicts of returned candidates are read only for scoring, never for routing.',
            'Same-stream continuation counts as one call and needs a decoder that can preserve state.',
            'Second model is prompt-only, same task/repeat seed; no counterfactual feedback-conditioned output.',
            'Fallback returns the second model unconditionally; no unpurchased candidate selection.',
            '8B public prefix evidence is not imputed when unavailable; all models have truncation-only results.',
            'Sandbox traps and incomplete checks abstain. Public passes only verify sampled examples.',
            'Fixed-cap cascade controls share the adaptive first-stage and trigger; only the second cap changes.',
            'Matched controls are expectations of label-independent mixtures of the fixed policies, not new runs.',
            'Nominal matching fixes expected allocated tokens; time matching fixes expected observed active time.',
            'Match weights are recomputed within paired bootstrap draws; intervals are exploratory, unadjusted.',
            'Elapsed time is archived GPU active time summed over purchased stages; excludes verification, pauses '
            'and model load/switch overhead. No new GPU calls or paid services.',
            'An always-resume-on-truncation rule equals fixed 24k on the same stream unless a public-pass prefix '
            'can be accepted early; it does not itself improve cost or accuracy.'
        ],
    )
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (('summary.csv', summaries), ('paired.csv', comparisons), ('per_run.csv', trace)):
        _save(OUT / f'budget_{name}', rows)
    metadata['replay_cpu_elapsed_seconds'] = perf_counter() - start
    _save(OUT / 'budget_protocol.json', metadata)
    for row in summaries:
        if all(row[k] == v for k, v in metadata['primary'].items()):
            print(f"{row['policy']}: {row['accuracy']:.2%}, {row['mean_active_seconds']:.2f} active s/request, "
                  f"{row['fallback_rate']:.2%} fallback")
    print(f"{len(runs) // 2} paired streams; public prefixes: {coverage}; results: {OUT}")


if __name__ == '__main__':
    main()
