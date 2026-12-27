"""Train Week 15's shared counterfactual heads from complete paired observations."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from math import ceil, isfinite, log, log1p

import numpy as np

from .week15_general import GeneralRouter, KINDS, context, features, predict, prompt_vector


def _group(c):
    return getattr(c, 'group', None) or c.request.prompt


def partitions(cases):
    groups = sorted({_group(c) for c in cases}, key=lambda g: sha256(g.encode()).digest())
    if len(groups) < 6:
        raise ValueError('Need at least six independent calibration groups')
    n = max(1, len(groups) // 6)
    allocation = {g: (0 if i < n else 1 if i < 2*n else 2 + i % 3) for i, g in enumerate(groups)}
    buckets = [[] for _ in range(5)]
    for c in cases:
        buckets[allocation[_group(c)]].append(c)
    return buckets  # conformal, probability calibration, then three cross-fit blocks


def profiles(cases, modes):
    """Smoothed empirical capabilities, prices per 1,000, and observed latency.

    No label or latency for the current inference request enters the vector.
    """
    result = {}
    for m in modes:
        by_kind = defaultdict(list)
        for c in cases:
            y, cost, d = c.truth[m], c.api[m], c.drafts[m]
            ms = (getattr(c, 'latency_ms', None) or {}).get(m)
            if y not in (0, 1) or not isfinite(cost) or cost < 0 or ms is not None and (not isfinite(ms) or ms < 0):
                raise ValueError('Invalid outcome, latency or price')
            by_kind[context(c.request)].append((y, cost*1000, d.truncated, d.valid, log1p(ms or 0), ms is not None))
        overall = np.mean([row for rows in by_kind.values() for row in rows], axis=0)
        local = {}
        for kind in KINDS:
            rows = by_kind[kind]
            local[kind] = (np.sum(rows, axis=0) + 6*overall) / (len(rows) + 6) if rows else overall
        strengths = [float(local[k][0]) for k in KINDS]
        result[m] = {k: [*map(float, row), float(overall[0]), *strengths] for k, row in local.items()}
    return result


def _examples(cases, menu, profile, singles, pairs):
    for c in cases:
        kind = context(c.request)
        for m in menu:
            x = (*features(c.request, c.drafts[m]), *profile[m][kind])
            y = int(c.truth[m])
            singles.append((x, 1-y))
            for j in menu:
                if m != j:
                    # Predict a raw replacement, not a chosen post-hoc winner.
                    pairs.append(((*x, *profile[j][kind]), int(c.truth[j])-y))


def _tree(node):
    if 'leaf_value' in node:
        return node['leaf_value']
    if node['decision_type'] != '<=':
        raise ValueError('Only continuous, finite features supported')
    return [node['split_feature'], node['threshold'], _tree(node['left_child']), _tree(node['right_child'])]


def _head(train, calibration, target):
    x = np.asarray([r[0] for r in train], dtype=np.float64)
    y = np.asarray([int(r[1] == target) for r in train])
    cx = np.asarray([r[0] for r in calibration], dtype=np.float64)
    cy = np.asarray([int(r[1] == target) for r in calibration])
    head = dict(bias=0., trees=[], slope=1., offset=0.)
    if len(np.unique(y)) == 1:
        head['bias'] = log((y.sum()+1)/(len(y)-y.sum()+1))
        scores = np.full(len(cx), head['bias'])
    else:
        import lightgbm as lgb
        params = dict(objective='binary', num_leaves=8, learning_rate=0.08, min_data_in_leaf=max(2, min(32, len(y)//20)),
                      lambda_l2=3., seed=42, deterministic=True, force_col_wise=True, num_threads=2, verbosity=-1)
        model = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=35)
        head['trees'] = [_tree(t['tree_structure']) for t in model.dump_model()['tree_info']]
        scores = model.predict(cx, raw_score=True, num_threads=2)
    # Monotone Platt scaling with ridge toward the identity for sparse groups.
    design = np.column_stack((scores, np.ones(len(scores))))
    params = np.array([1., 0.])
    for _ in range(12):
        p = 1/(1 + np.exp(-np.clip(design @ params, -40, 40)))
        gradient = design.T @ (p - cy) + 8*(params - (1., 0.))
        curvature = design.T @ ((p*(1-p))[:, None]*design) + 8*np.eye(2)
        params -= np.linalg.solve(curvature, gradient)
        params[0] = max(0., params[0])
    head['slope'], head['offset'] = map(float, params)
    if not np.allclose([predict(head, row) for row in cx], 1/(1+np.exp(-np.clip(design @ params, -40, 40)))):
        raise ValueError('Exported trees disagree with native booster on calibration data')
    return head


def _quantile(values, alpha, upper):
    index = ceil((len(values)+1)*(1-alpha)) - 1
    return min(upper, sorted(values)[index]) if index < len(values) else upper


def train(cases, modes, held_model):
    if (len(set(modes)) != len(modes) or not all(isinstance(m, str) and m for m in modes)
            or held_model is not None and held_model not in modes):
        raise ValueError('Invalid model menu or held model')
    active = tuple(m for m in modes if m != held_model)
    if len(active) < 2:
        raise ValueError('Need at least two training models')
    conformal, calibration, *blocks = partitions(cases)
    fit_rows = [c for block in blocks for c in block]
    single, pair, cs, cp = [], [], [], []
    for i, block in enumerate(blocks):
        other = [c for j, rows in enumerate(blocks) if j != i for c in rows]
        _examples(block, active, profiles(other, active), single, pair)
    profile = profiles(fit_rows, modes)
    _examples(calibration, active, profile, cs, cp)
    heads = dict(risk=_head(single, cs, 1), repair=_head(pair, cp, 1), harm=_head(pair, cp, -1))
    by_kind = defaultdict(list)
    for c in fit_rows:
        by_kind[context(c.request)].append(prompt_vector(c.request))
    support = {k: [np.mean(v, axis=0).tolist(), np.maximum(0.25, np.std(v, axis=0)).tolist()]
               for k, v in by_kind.items()}
    router = GeneralRouter(profile, heads, support, 1., 1e6)
    nonconformity, distance = defaultdict(float), defaultdict(float)
    for c in conformal:
        req = c.request
        first = router.start(req, active)
        risk = predict(heads['risk'], (*features(req, c.drafts[first]), *profile[first][context(req)]))
        g = _group(c)
        nonconformity[g] = max(nonconformity[g], risk if c.truth[first] else 1-risk)
        distance[g] = max(distance[g], router.distance(req))
    router.risk_cut = _quantile(nonconformity.values(), 0.1, 1.)
    router.distance_cut = _quantile(distance.values(), 0.05, 1e6)
    return router
