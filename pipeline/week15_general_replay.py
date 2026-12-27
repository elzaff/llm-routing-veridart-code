"""Reproduce the Week 15 generalization experiments from the local archives."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from statistics import fmean
from time import perf_counter

from .week12 import TRANSFER_MODES
from .week12_data import MAIN, ROOT, archived, load_cases
from .week12_report import _paired, _write_csv
from .week15 import OUT, _anchored, _summary, replay
from .week15_general import GeneralRouter, fit_general
from .week15_learn import profiles
from .week15_policy import Router, fit

RESULTS = OUT / 'general'


def _holdout(rows, fold):
    train = [r for r in rows if r.fold != fold]
    held = {r.group for r in rows if r.fold == fold}
    if not held or any(r.group in held for r in train):
        raise ValueError('Missing or overlapping evaluation groups')
    return train


def _export(model, filename):
    path = RESULTS / filename
    model.save(path)
    if path.stat().st_size >= 5_000_000 or GeneralRouter.load(path) != model:
        raise ValueError('Policy exceeds size limit or changed after serialization')
    return dict(bytes=path.stat().st_size, sha256=sha256(path.read_bytes()).hexdigest(),
                risk_cut=model.risk_cut, distance_cut=model.distance_cut)


def _report(name, cases, models, modes):
    records = defaultdict(list)
    for case in cases:
        baseline, general, adapted = models[case.fold]
        variants = [('original', baseline, {}), ('general', general, {}),
                    ('unguarded', general, {'guard': False})]
        if adapted:
            variants.extend([('expanded_base', adapted[0], {}), ('expanded', adapted[1], {})])
        oracle = int(any(case.truth[m] for m in modes))
        for label, router, opts in variants:
            row = replay(case, router, allowed=modes, **opts)
            row.update(oracle=oracle, fold=case.fold)
            if row['first'] not in modes or row['second'] and row['second'] not in modes:
                raise ValueError('Unequal model menus')
            records[label].append(row)
    summaries, paired, slices, calibration = [], [], [], []
    for label, rows in records.items():
        base = records['original']
        summary = _summary(rows, base)
        bins = defaultdict(list)
        for r in rows:
            bins[min(9, int(10*r['risk']))].append(r)
        ece = 0.
        for k, batch in sorted(bins.items()):
            p = fmean(r['risk'] for r in batch)
            error = fmean(1-r['first_passed'] for r in batch)
            ece += len(batch)*abs(error-p)/len(rows)
            calibration.append(dict(policy=label, bin_low=k/10, n=len(batch), risk=p, error=error))
        brier = fmean((r['risk']+r['first_passed']-1)**2 for r in rows)
        summaries.append(dict(policy=label, **summary, brier=brier, ece=ece,
                              ood=sum(r['ood'] for r in rows) if 'ood' in rows[0] else None,
                              certain=sum(r['certain'] for r in rows) if 'certain' in rows[0] else None))
        print(name, label, summary['passed'], '/', len(rows), 'gate %.2f, calls %d' %
              (summary['gate_pct'], summary['calls']), flush=True)
        if label in ('general', 'expanded'):
            paired.extend(_paired(name, records, label))
            _write_csv(RESULTS / f'{name}_{label}_decisions.csv', rows)
        for kind in sorted({r['task_type'] for r in rows}):
            slices.append(dict(policy=label, task=kind,
                               **_summary([r for r in rows if r['task_type'] == kind],
                                          [r for r in base if r['task_type'] == kind])))
    _write_csv(RESULTS / f'{name}_summary.csv', summaries)
    _write_csv(RESULTS / f'{name}_paired.csv', paired)
    _write_csv(RESULTS / f'{name}_slices.csv', slices)
    _write_csv(RESULTS / f'{name}_calibration.csv', calibration)
    return summaries


def _pilot(cases, modes):
    policies = {}
    for fold in range(5):
        train = _holdout(cases, fold)
        policies[fold] = _anchored(train, modes), fit_general(train, modes), None
    return policies


def fresh_report():
    from .week15_fresh import load_fresh
    onboarding, test = load_fresh()
    if {r.group for r in onboarding} & {r.group for r in test}:
        raise ValueError('Fresh evaluation overlaps onboarding')
    modes = tuple(onboarding[0].drafts)
    source = GeneralRouter.load(RESULTS / 'router.json')
    adapted = replace(source, profiles=profiles(onboarding, modes))
    export = _export(adapted, 'smollm2.json')
    baseline = fit(onboarding, modes)
    _report('fresh', test, dict.fromkeys({r.fold for r in test}, (baseline, adapted, None)), modes)
    return export


def run():
    from .week15_splits import stress
    start = perf_counter()
    RESULTS.mkdir(exist_ok=True)
    frozen = json.loads((OUT / 'manifest.json').read_text(encoding='utf8'))
    pilot, raw = load_cases(ROOT, archived())
    if raw != frozen['pilot']['raw']:
        raise ValueError('Changed pilot archive')
    full = tuple(sorted(pilot[0].drafts))
    matched = TRANSFER_MODES
    meta = dict(pilot=raw, full=full, matched=matched, seed=42, bootstrap_replicates=5000, exports={})
    scores = _report('pilot7', pilot, _pilot(pilot, full), full)
    if scores[0]['passed'] != 467:
        raise ValueError('Changed seven-mode reference')
    _report('pilot3', pilot, _pilot(pilot, matched), matched)
    meta['exports']['router'] = _export(fit_general(pilot, full), 'router.json')
    reduced = fit_general(pilot, matched)
    meta['exports']['router3'] = _export(reduced, 'router3.json')
    stress(pilot, RESULTS)
    excluded = {r.group for r in pilot}
    large, raw = load_cases(MAIN, {}, excluded)
    if raw != frozen['transfer']['raw'] or any(r.group in excluded for r in large):
        raise ValueError('Changed transfer archive or overlapping sources')
    meta['transfer'] = raw
    prior = Router.load(OUT / 'router_non_thinking.json')
    # Separate inductive transfer from adapting to the target distribution.
    models = {}
    for k in range(5):
        pool = pilot + _holdout(large, k)
        models[k] = prior, reduced, (_anchored(pool, matched), fit_general(pool, matched))
    scores = _report('transfer3', large, models, matched)
    if scores[0]['passed'] != 5500:
        raise ValueError('Changed transfer reference')
    meta['exports']['expanded'] = _export(fit_general(pilot + large, matched), 'expanded.json')
    meta['exports']['fresh'] = fresh_report()
    meta['wall_seconds'] = perf_counter()-start
    (RESULTS / 'manifest.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    run()
