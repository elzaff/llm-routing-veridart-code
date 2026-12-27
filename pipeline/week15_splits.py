"""Group-disjoint dataset and model holdouts on frozen Week 12 draws."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean

from .week12_data import ROOT, Case, _frozen
from .week12_report import _write_csv
from .week15_policy import Decision


def _sizes(train, test, *, overlap_dropped=0, test_fold=None):
    train_groups = {c.group for c in train}
    test_groups = {c.group for c in test}
    if not train_groups or not test_groups or train_groups & test_groups:
        raise ValueError('Stress split requires nonempty, group-disjoint partitions')
    return dict(train_n=len(train), train_groups=len(train_groups), test_groups=len(test_groups),
                overlap_dropped=overlap_dropped, test_fold=test_fold)


def stress(pilot: list[Case], out: Path) -> list[dict]:
    """Write per-holdout results. Training counts cover the pool before internal calibration."""
    from .week15 import _record, _summary, replay
    from .week15_general import fit_general

    dataset_by_task = {t['task_id']: t['dataset'] for t in map(json.loads, _frozen(ROOT / 'tasks.jsonl'))}
    by_dataset: dict[str, list[Case]] = {}
    for c in pilot:
        by_dataset.setdefault(dataset_by_task[c.task_id], []).append(c)
    fold_train = [c for c in pilot if c.fold != 0]
    fold_test = [c for c in pilot if c.fold == 0]
    fold_sizes = _sizes(fold_train, fold_test, test_fold=0)
    modes = tuple(sorted(pilot[0].drafts))
    results = []

    def route(cases, router, first_model=''):
        rows = []
        for c in cases:
            row = replay(c, router, first_model=first_model)
            if first_model and row['first'] != first_model:
                raise ValueError('Stress router ignored the pinned first model')
            rows.append(row)
        return rows

    def first_only(cases, routed):
        return [_record(c, Decision(r['first'], '', r['first'], None, 0., 'first_only'))
                for c, r in zip(cases, routed, strict=True)]

    def collect(split, holdout, sizes, variants, model=''):
        for policy, (rows, reference) in variants.items():
            summary = _summary(rows, variants[reference][0])
            fit_delta = []
            if policy == 'held_pinned':
                fit_delta = [r['passed'] - b['passed']
                             for r, b in zip(rows, variants['full_fit_pinned'][0], strict=True)]
            held_first = sum(r['first'] == model for r in rows) if model else None
            held_second = sum(r['second'] == model for r in rows) if model else None
            assessed = policy != 'first_only'
            results.append(dict(split=split, holdout=holdout, policy=policy, reference=reference,
                                **sizes, **summary, gate=summary['n'] - summary['missed'] - summary['unnecessary'],
                                ood=sum(r['ood'] for r in rows) if assessed else None,
                                certain=sum(r['certain'] for r in rows) if assessed else None,
                                mean_risk=fmean(r['risk'] for r in rows) if assessed else None,
                                risk_brier=fmean((r['risk'] + r['first_passed'] - 1) ** 2
                                                 for r in rows) if assessed else None,
                                held_first=held_first, held_second=held_second,
                                held_returned=sum(r['returned'] == model for r in rows) if model else None,
                                held_calls=held_first + held_second if model else None,
                                full_fit_fixes=fit_delta.count(1) if fit_delta else None,
                                full_fit_harms=fit_delta.count(-1) if fit_delta else None))

    for dataset, test in sorted(by_dataset.items()):
        held_groups = {c.group for c in test}
        # CRUX input and output can share a source group across dataset labels.
        train = [c for c in pilot if dataset_by_task[c.task_id] != dataset and c.group not in held_groups]
        sizes = _sizes(train, test, overlap_dropped=len(pilot) - len(test) - len(train))
        routed = route(test, fit_general(train, modes))
        collect('leave_one_dataset_out', dataset, sizes, {
            'general': (routed, 'first_only'),
            'first_only': (first_only(test, routed), 'first_only'),
        })

    full_fit = fit_general(fold_train, modes)
    full_free = route(fold_test, full_fit)
    for model in modes:
        held_fit = fit_general(fold_train, modes, held_model=model)
        held_pinned = route(fold_test, held_fit, first_model=model)
        collect('leave_one_model_out', model, fold_sizes, {
            'held_pinned': (held_pinned, 'first_only'),
            'first_only': (first_only(fold_test, held_pinned), 'first_only'),
            'full_fit_pinned': (route(fold_test, full_fit, first_model=model), 'first_only'),
            'held_free': (route(fold_test, held_fit), 'full_fit_free'),
            'full_fit_free': (full_free, 'full_fit_free'),
        }, model=model)

    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / 'stress_summary.csv', results)
    return results
