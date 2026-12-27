"""Week 15: compare pure routers, with no generators, tools or paid endpoints."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .week12 import RESULTS, TRANSFER_MODES, bill
from .week12_data import ROOT, MAIN, archived, load_cases
from .week12_policy import EXPERT, FAST, PLAIN
from .week12_report import _paired, _write_csv
from .week13_policy import start
from .week15_policy import Decision, Router, context, fit

OUT = Path('weeks/week15_pure_routing/results')
PILOT_CONTROL = Path('weeks/week13_adaptive_routing/results/pilot_decisions.csv')
CONTROL = {
    'pilot': (PILOT_CONTROL, '41de3ece2472f290e9e49417f7a603026de4c68938d999e3ebd55f7cc046f368',
              'guarded_pure', 466),
    'transfer': (RESULTS / 'transfer_decisions.csv', '5e052a474dc0230257c53574fd5e5a21a74837ecc78278e5bb30c52131bdb914',
                 'v2', 5371),
}


def _record(c, decision):
    passed, api, gpu = bill(c, decision, c)
    correct = c.truth[decision.first]
    return dict(task_id=c.task_id, run_id=c.run_id, group=c.group, task_type=c.task_type,
                first=decision.first, second=decision.second, returned=decision.returned,
                reason=decision.reason, risk=decision.risk, gain=decision.gain,
                calls=1 + bool(decision.second), first_passed=correct, passed=passed,
                joint=int(passed and (not c.has_tests or c.drafts[decision.returned].valid)),
                gate=int(bool(decision.second) != bool(correct)), oracle=int(any(c.truth.values())),
                api=api, gpu=gpu)


def baseline(dataset, cases):
    path, digest, policy, expected = CONTROL[dataset]
    raw = path.read_bytes().replace(b'\r\n', b'\n')
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'Changed {dataset} reference')
    lookup = {(r['task_id'], int(r['run_id'])): r for r in csv.DictReader(raw.decode().splitlines())
              if r['policy'] == policy}
    result = []
    for c in cases:
        r = lookup.pop((c.task_id, c.run_id))
        choice = Decision(r['first'], r['second'], r['returned'], None, None, policy)
        if r['second'] and int(r['second_run']) != c.run_id:
            raise ValueError('Unexpected control draw')
        row = _record(c, choice)
        if (row['passed'] != int(r['passed']) or r['group'] != c.group
                or abs(row['api'] - float(r['api'])) > 1e-10):
            raise ValueError('Control does not match frozen grid')
        result.append(row)
    if lookup or sum(row['passed'] for row in result) != expected:
        raise ValueError('Missing control decisions')
    return result


def replay(c, router, **options):
    calls = []

    def get(model):
        if len(calls) == 2 or model in calls:
            raise ValueError('Only two different purchases permitted')
        calls.append(model)
        return c.drafts[model]

    decision = router.route(c.request, get, **options)
    if decision.returned not in calls or calls != [m for m in (decision.first, decision.second) if m]:
        raise ValueError('Unpaid model or missing draft')
    row = _record(c, decision)
    if hasattr(decision, 'ood'):
        row.update(ood=decision.ood, certain=decision.certain, repair=decision.repair,
                   harm=decision.harm, distance=decision.distance, second_risk=decision.second_risk)
    return row


def _variants(cases, routers, expert):
    rows = defaultdict(list)
    free = {fold: replace(models[0], anchors=None) for fold, models in routers.items()}
    for c in cases:
        model, previous, efficient = routers[c.fold]
        prior = start(c.request, expert)
        options = {'first_model': prior, 'force_fallback': expert if prior != expert else PLAIN if expert == EXPERT else FAST}
        rows['pure'].append(replay(c, model))
        rows['unconstrained'].append(replay(c, free[c.fold]))
        rows['no_new_checks'].append(replay(c, previous))
        rows['hard_only'].append(replay(c, model, soft=False))
        rows['fixed_start'].append(replay(c, model, first_model=prior))
        rows['fixed_pair'].append(replay(c, model, **options))
        rows['efficient'].append(replay(c, efficient))
        rows['strong'].append(_record(c, Decision(expert, '', expert, None, None, 'single')))
        rows['first_only'].append(_record(c, Decision(rows['pure'][-1]['first'], '', rows['pure'][-1]['first'],
                                                      rows['pure'][-1]['risk'], 0., 'no_escalation')))
    return rows


def _summary(rows, base):
    delta = [r['passed'] - b['passed'] for r, b in zip(rows, base, strict=True)]
    n = len(rows)
    passed = sum(r['passed'] for r in rows)
    oracle = sum(r['oracle'] for r in rows)
    missed = sum(not r['first_passed'] and not r['second'] for r in rows)
    unnecessary = sum(r['first_passed'] and bool(r['second']) for r in rows)
    return dict(n=n, passed=passed, pass_pct=100*passed/n, joint=sum(r['joint'] for r in rows),
                first_passed=sum(r['first_passed'] for r in rows), oracle=oracle,
                coverage_pct=100*passed/oracle if oracle else None, gate_pct=100*(1-(missed+unnecessary)/n),
                missed=missed, unnecessary=unnecessary, fixes=delta.count(1), harms=delta.count(-1),
                calls=sum(r['calls'] for r in rows), max_calls=max(r['calls'] for r in rows),
                api_usd_1k=1000*fmean(r['api'] for r in rows), gpu_usd_1k=1000*fmean(r['gpu'] for r in rows))


def _calibration(dataset, rows):
    bins = defaultdict(list)
    for r in rows:
        bins[min(9, int(10*r['risk']))].append(r)
    stats = []
    for index, batch in sorted(bins.items()):
        stats.append(dict(bin_low=index/10, n=len(batch), predicted=fmean(r['risk'] for r in batch),
                          observed=fmean(1 - r['first_passed'] for r in batch)))
    _write_csv(OUT / f'{dataset}_calibration.csv', stats)
    return dict(brier=fmean((r['risk'] + r['first_passed'] - 1)**2 for r in rows),
                ece=sum(s['n'] * abs(s['predicted']-s['observed']) for s in stats)/len(rows))


def report(dataset, cases, routers, expert):
    base = baseline(dataset, cases)
    records = _variants(cases, routers, expert)
    reference = CONTROL[dataset][2]
    records[reference] = base
    summaries, slices, paired = [], [], []
    types = sorted({c.task_type for c in cases})
    for name, rows in records.items():
        summary = _summary(rows, base)
        summaries.append(dict(policy=name, **summary))
        print(dataset, name, summary['passed'], '/', len(rows), 'gate %.2f, coverage %.2f, USD %.4f' %
              (summary['gate_pct'], summary['coverage_pct'], summary['api_usd_1k']), flush=True)
        for task in types:
            slices.append(dict(policy=name, task=task, **_summary([r for r in rows if r['task_type'] == task],
                                                                  [r for r in base if r['task_type'] == task])))
    for name in ('pure', 'fixed_start', 'fixed_pair', 'efficient', 'unconstrained'):
        comparators = records if name == 'pure' else {name: records[name], reference: base}
        paired.extend(_paired(dataset, comparators, name))
    for metric in ('gate', 'first_passed'):
        comparisons = {k: [dict(group=r['group'], passed=r[metric], api=0., gpu=0.) for r in records[k]]
                       for k in ('pure', reference)}
        result, = _paired(dataset, comparisons, 'pure')
        _write_csv(OUT / f'{dataset}_{metric}_paired.csv', [{k: v for k, v in result.items() if 'usd' not in k}])
    _write_csv(OUT / f'{dataset}_summary.csv', summaries)
    _write_csv(OUT / f'{dataset}_paired.csv', paired)
    _write_csv(OUT / f'{dataset}_slices.csv', slices)
    _write_csv(OUT / f'{dataset}_decisions.csv', [dict(policy=name, **row) for name in ('pure', reference)
                                                  for row in records[name]])
    return dict(groups=len({c.group for c in cases}), draws=len(cases), reference=reference,
                control_sha256=CONTROL[dataset][1], triggers=Counter(r['reason'] for r in records['pure']),
                calibration=_calibration(dataset, records['pure']))


def _anchored(cases, modes):
    expert = EXPERT if EXPERT in modes else PLAIN
    anchors = {}
    for c in cases:
        first = start(c.request, expert)
        second = expert if first != expert else PLAIN if expert == EXPERT else FAST
        anchors[context(c.request)] = [first, second]
    return replace(fit(cases, modes), anchors=anchors)


def train(cases, modes):
    model = _anchored(cases, modes)
    previous = replace(fit(cases, modes, verify=False), anchors=model.anchors)
    return model, previous, replace(model, price_weight=0.01, anchors=None)


def _export(samples, model, filename):
    path = OUT / filename
    model.save(path)
    restored = Router.load(path)
    if restored != model:
        raise ValueError('Changed serialized policy')
    timings = []
    for c in samples:
        start_time = perf_counter()
        restored.route(c.request, c.drafts.__getitem__)
        timings.append((perf_counter() - start_time)*1e6)
    return dict(bytes=path.stat().st_size, cached_p50_us=float(np.median(timings)),
                cached_p95_us=float(np.percentile(timings, 95)))


def run(pilot_only):
    start_time = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    expected = json.loads((RESULTS / 'manifest.json').read_text(encoding='utf8'))
    small, raw = load_cases(ROOT, archived())
    if raw != expected['pilot_raw']:
        raise ValueError('Pilot candidate hash mismatch')
    modes = tuple(sorted(small[0].drafts))
    routers = {}
    for fold in range(5):
        learning = [c for c in small if c.fold != fold]
        held = {c.group for c in small if c.fold == fold}
        if not held or any(c.group in held for c in learning):
            raise ValueError('Source group leakage')
        routers[fold] = train(learning, modes)
    pilot = report('pilot', small, routers, EXPERT)
    pilot.update(raw=raw, export=_export(small, _anchored(small, modes), 'router.json'))
    metadata = dict(pilot=pilot, max_calls=2, bootstrap_replicates=5000, seed=42, unit='source_group')
    if not pilot_only:
        # Shared checkpoints only. Freeze all policies before opening the large archive.
        reduced = train(small, TRANSFER_MODES)
        export = _export(small, reduced[0], 'router_non_thinking.json')
        excluded = {c.group for c in small}
        large, raw = load_cases(MAIN, {}, excluded)
        if raw != expected['transfer_raw'] or any(c.group in excluded for c in large):
            raise ValueError('Transfer leakage or candidate hash mismatch')
        transfer = report('transfer', large, dict.fromkeys(range(5), reduced), PLAIN)
        transfer.update(raw=raw, export=export)
        metadata['transfer'] = transfer
    metadata['wall_seconds'] = perf_counter() - start_time
    path = OUT / ('pilot_manifest.json' if pilot_only else 'manifest.json')
    path.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-only', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.pilot_only)
