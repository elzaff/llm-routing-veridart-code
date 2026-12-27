"""Week 13 extension: public-example repair, before or after the second call.

uv run --no-project --python 3.12 --with numpy --with pydantic-monty==1.7.0 --with wasmtime==51.0.0 python -B -m pipeline.week13_recovery
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

from pydantic_monty import Monty

from .prompts import extract_code
from .week12_data import MAIN, ROOT, _frozen, archived, load_cases
from .week12_report import _paired, _write_csv
from .week13_mutate import repair
from .week13_synthesize import synthesize
from .week13_wasi import DIGEST, Sandbox, exact_checks

WEEK = Path('weeks/week13_adaptive_routing')
OUT = WEEK / 'results_recovery'
POLICIES = ('guarded_hybrid', 'local_after', 'local_first', 'specialist', 'combined')


@dataclass(frozen=True)
class Public:
    prompt: str
    entry: str
    checks: tuple[str, ...]

    @property
    def repair(self):
        return self.checks[0].lstrip().startswith('def check(')

    @property
    def digest(self):
        message = self.prompt + '\nPublic checks:\n' + '\n'.join(self.checks)
        return sha256(message.encode()).hexdigest()

    @classmethod
    def from_case(cls, case, task):
        if not case.has_tests or case.source not in ('example_test', 'test_list'):
            return None
        return cls(case.prompt, task['entry_point'], tuple(task['sample_tests']))


@dataclass(frozen=True)
class Recovery:
    action: str
    code: str
    calls: int
    external: bool = False


class Candidates:
    def __init__(self, pool, sandbox, cache):
        self.pool, self.sandbox = pool, sandbox
        self.experts = {r['request_sha256']: extract_code(r['raw']) for r in cache['rows']}
        if len(self.experts) != len(cache['rows']):
            raise ValueError('Duplicate specialist answer')
        self.local = {}
        self.trace = []

    def propose(self, public):
        if public not in self.local:
            start = perf_counter()
            generate = repair(self.pool, public.prompt, public.checks) if public.repair else synthesize(
                public.prompt, public.checks)
            status = self.validate(public, generate) if generate else 'abstain'
            self.trace.append(dict(request_sha256=public.digest, method='mutation' if public.repair else 'synthesis',
                                   code=generate, public=status, seconds=perf_counter() - start))
            self.local[public] = generate if status == 'pass' else None
        return self.local[public]

    def validate(self, public, code):
        return self.sandbox.score(code, public.entry, '\n'.join(public.checks)) if code else 'empty'

    def choose(self, policy, public, first, second):
        """None retains the old two-call path. The specialist never observes Qwen's second answer."""
        if public is None or first.valid:
            return None
        if policy in ('specialist', 'combined') and public.repair:
            code = self.experts[public.digest]
            if self.validate(public, code) == 'pass':
                return Recovery('specialist', code, 2, True)
            if policy == 'combined' and (patch := self.propose(public)):
                return Recovery('mutation', patch, 2, True)
            return Recovery('keep_first', first.code, 2, True)
        if policy == 'specialist':
            return None
        before = policy == 'local_first'
        if (before or not second().valid) and (patch := self.propose(public)):
            return Recovery('mutation' if public.repair else 'synthesis', patch, 1 if before else 2)
        return None


def reference(dataset, cases):
    with (WEEK / 'results' / f'{dataset}_decisions.csv').open(encoding='utf8') as f:
        data = [r for r in csv.DictReader(f) if r['policy'] == 'guarded_hybrid']
    for c, r in zip(cases, data, strict=True):
        if (c.task_id, c.run_id, c.group) != (r['task_id'], int(r['run_id']), r['group']):
            raise ValueError('Misaligned guarded row')
        for k in ('passed', 'joint', 'calls'):
            r[k] = int(r[k])
        for k in ('api', 'gpu'):
            r[k] = float(r[k])
        if r['second'] and (r['second'] == r['first'] or int(r['second_run']) != c.run_id):
            raise ValueError('Reference must use distinct models from the same draw')
    expected = 482 if dataset == 'pilot' else 5854
    if sum(r['passed'] for r in data) != expected:
        raise ValueError('Unexpected Week 13 control')
    return data


def plan(cases, tasks, baseline, candidates, policies=POLICIES):
    """Lock the complete action set before opening any new final checks."""
    actions = {}
    for i, (case, base) in enumerate(zip(cases, baseline, strict=True)):
        public = Public.from_case(case, tasks[case.task_id])
        if public is None or case.drafts[base['first']].valid:
            continue
        if not base['second']:
            raise ValueError('Public failure without a second purchase in the frozen policy')
        for name in policies[1:]:
            chosen = candidates.choose(name, public, case.drafts[base['first']], lambda: case.drafts[base['second']])
            if chosen:
                actions[i, name] = chosen
    return actions


def grade(dataset, cases, baseline, tasks, actions, sandbox, names=POLICIES, out=OUT):
    policies = {name: list(baseline) for name in names}
    changed = []
    for (i, name), selection in actions.items():
        case, base = cases[i], baseline[i]
        task = tasks[case.task_id]
        public = Public.from_case(case, task)
        if len(task['tests']) != 1:
            raise ValueError('Expected one complete private test script')
        checks = task['tests'][0]
        if not public.repair:
            checks = exact_checks(checks, public.entry)
        original = case.drafts[base['returned']].code
        old = sandbox.score(original, public.entry, checks) if original.strip() else 'empty'
        if int(old == 'pass') != base['passed']:
            raise ValueError(f'Changed grading of reference {case.task_id} draw {case.run_id}: {old}')
        status = sandbox.score(selection.code, public.entry, checks) if selection.code.strip() else 'empty'
        y = int(status == 'pass')
        passed_public = selection.action != 'keep_first'
        row = dict(base, passed=y, joint=int(y and passed_public), calls=selection.calls)
        if selection.external or selection.calls == 1:
            row.update(api=case.api[base['first']], gpu=case.gpu[base['first']])
        policies[name][i] = row
        changed.append(dict(policy=name, task_id=case.task_id, group=case.group, run_id=case.run_id,
                            first=base['first'], second='specialist' if selection.external else
                            base['second'] if selection.calls == 2 else '', action=selection.action,
                            request_sha256=public.digest, result_sha256=sha256(selection.code.encode()).hexdigest(),
                            calls=selection.calls, public=int(passed_public), original=base['passed'],
                            new=y, verdict=status, qwen_api=row['api'], reference_wasi=old))
    _write_csv(out / f'{dataset}_changes.csv', changed)
    return policies


def report(dataset, policies, actions, out=OUT):
    control = policies['guarded_hybrid']
    summaries, paired = [], []
    for name, rows in policies.items():
        deltas = [r['passed'] - b['passed'] for r, b in zip(rows, control, strict=True)]
        external = [c for (_, label), c in actions.items() if label == name and c.external]
        price = 1000 * fmean(r['api'] for r in rows)
        calls = max(r['calls'] for r in rows)
        if calls > 2:
            raise ValueError('Call budget exceeded')
        info = dict(dataset=dataset, policy=name, n=len(rows), passed=sum(r['passed'] for r in rows),
                    accuracy_pct=100 * fmean(r['passed'] for r in rows), joint_passed=sum(r['joint'] for r in rows),
                    fixes=deltas.count(1), harms=deltas.count(-1),
                    groups_changed=len({r['group'] for r, delta in zip(rows, deltas) if delta}),
                    max_calls=calls, mean_calls=fmean(r['calls'] for r in rows), specialist_calls=len(external),
                    qwen_usd_1k=price, api_usd_1k='' if external else price)
        if external:
            info['specialist_cap_usd_per_call'] = (5 - price) * len(rows) / (1000 * len(external))
        else:
            info['specialist_cap_usd_per_call'] = ''
        summaries.append(info)
        print(dataset, name, info['passed'], '/', info['n'], 'fix/harm', info['fixes'], info['harms'],
              'Qwen USD/1k', round(price, 4), 'external', len(external), flush=True)
        if name != 'guarded_hybrid':
            effect, = _paired(dataset, {name: rows, 'guarded_hybrid': control}, name)
            if external:
                for k in effect:
                    if 'usd' in k:
                        effect[k] = None
            paired.append(effect)
    _write_csv(out / f'{dataset}_summary.csv', summaries)
    _write_csv(out / f'{dataset}_paired.csv', paired)


def evaluate(dataset, cases, sandbox, pool):
    root = ROOT if dataset == 'pilot' else MAIN
    suffix = '' if dataset == 'pilot' else '_transfer'
    cache = (OUT / f'specialist{suffix}.json').read_bytes()
    candidates = Candidates(pool, sandbox, json.loads(cache))
    tasks = {t['task_id']: t for t in map(json.loads, _frozen(root / 'tasks.jsonl'))}
    baseline = reference(dataset, cases)
    actions = plan(cases, tasks, baseline, candidates)
    trace = dict(wasi_sha256=DIGEST, specialist_sha256=sha256(cache).hexdigest(),
                 local=candidates.trace, specialist_requests=len(candidates.experts))
    (OUT / f'{dataset}_sources.json').write_text(json.dumps(trace, indent=2) + '\n', encoding='utf8')
    report(dataset, grade(dataset, cases, baseline, tasks, actions, sandbox), actions)


def run_archives(evaluator, pilot_only):
    data = json.loads((WEEK / 'results/manifest.json').read_text(encoding='utf8'))
    sandbox = Sandbox()
    small, digest = load_cases(ROOT, archived())
    if digest != data['pilot_raw']:
        raise ValueError('Pilot archive changed')
    with Monty(max_processes=1) as pool:
        evaluator('pilot', small, sandbox, pool)
        if not pilot_only:
            large, digest = load_cases(MAIN, {}, {c.group for c in small})
            if digest != data['transfer_raw']:
                raise ValueError('Transfer archive changed')
            evaluator('transfer', large, sandbox, pool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-only', action='store_true')
    run_archives(evaluate, parser.parse_args().pilot_only)


if __name__ == '__main__':
    main()
