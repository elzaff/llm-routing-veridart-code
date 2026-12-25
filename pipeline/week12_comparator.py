"""Week 9 VeriDART replay with a fixed expert and at most two paid calls.

The public output contract replaces Week 9's inferred dataset task type. A
structural prompt ridge still learns action-specific quality and cost residuals.
The verifier uses cached single-draft signals, not agreement, dry-run, or hidden
results. Its scaler and classifier are frozen before calibration on disjoint
groups. Training cascade targets use a third, unseen set of groups. Calibration
is an empirical cutoff on eligible wrong drafts, not a conformal guarantee.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import log, log1p
import re

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .week12_policy import Draft, KINDS

_GAMMA = 0.02
_QUALITY_ALPHAS = (25.0, 100.0, 500.0, 2000.0)
_COST_ALPHAS = (10.0, 50.0, 250.0)
_NO_TEST_CUTOFF = log(0.58 / (1 - 0.58))
_PROMPT_SIGNALS = tuple(map(re.compile, (
    r'(?im)^[ \t]*(?:def |class |for |while |if |return |import |from )',
    r'(?i)\b(?:assert|input|output|example)\b|>>>',
    r'(?i)\b(?:raise|traceback|incorrect|exception|bug|fix)\b',
    r'(?i)\b(?:graph|dynamic programming|tree|modulo|subsequence|bitmask)\b',
    r'(?i)\b(?:numpy|pandas|scipy|sklearn|matplotlib|torch|tensorflow)\b',
    r'(?i)\b(?:1e[5-9]|1000000*|10\s*\^\s*[5-9]|10\s*\*\*\s*[5-9])\b',
)))


def _prompt_features(cases):
    kind = np.array([KINDS.index(case.kind) for case in cases], dtype=np.intp)
    structure = np.empty((len(cases), 3 + len(_PROMPT_SIGNALS)))
    for i, case in enumerate(cases):
        text = case.prompt
        structure[i] = (log1p(len(text)), log1p(text.count('\n')), log1p(text.count('```')),
                        *(log1p(len(p.findall(text))) for p in _PROMPT_SIGNALS))
    return kind, np.column_stack((np.eye(len(KINDS))[kind], structure))


def _draft_features(draft: Draft, has_tests: bool) -> tuple[float, ...]:
    lines = draft.code.splitlines()
    return (
        float(draft.compile_ok), float(draft.valid), float(draft.truncated), float(has_tests),
        log1p(draft.output_tokens), log1p(draft.reasoning_tokens),
        log1p(draft.output_tokens / max(draft.prompt_tokens, 1)),
        log1p(len(draft.code)), log1p(len(lines)),
        1 - len(set(lines)) / len(lines) if lines else 0.0,
    )


@dataclass(frozen=True, slots=True)
class _Verifier:
    weights: np.ndarray
    bias: float
    cutoff: float


def _fit_verifier(x, y, valid, proper, calibration, *, constant=False) -> _Verifier:
    labels = y[proper]
    rate = float(labels.mean())
    if constant or len(labels) < 15 or rate in (0.0, 1.0):
        weights = np.zeros(x.shape[1])
        bias = log(rate / (1 - rate)) if 0 < rate < 1 else float('inf' if rate else '-inf')
    else:
        scaler = StandardScaler(copy=False)
        scaled = scaler.fit_transform(x[proper])
        clf = LogisticRegression(C=0.5, solver='liblinear').fit(scaled, labels)
        # Fold scaling into the affine score; no per-request scaler or sigmoid.
        weights = clf.coef_[0] / scaler.scale_
        bias = float(clf.intercept_[0] - scaler.mean_ @ weights)

    wrong = calibration[(y[calibration] == 0) & valid[calibration]]
    cutoff = (float(np.quantile(x[wrong] @ weights + bias, 0.85, method='higher'))
              if len(wrong) >= 5 else 0.0)
    return _Verifier(weights, bias, cutoff)


def _residual_data(x, xt, kinds, test_kinds, y):
    # Unseen contracts use the fit partition's overall action rates and costs.
    prior = np.broadcast_to(y.mean(axis=0), (len(KINDS), y.shape[1])).copy()
    for kind in np.unique(kinds):
        prior[kind] = y[kinds == kind].mean(axis=0)
    scaler = StandardScaler()
    return scaler.fit_transform(x), scaler.transform(xt), y - prior[kinds], prior[test_kinds]


def _predict_actions(x, xt, kinds, test_kinds, targets, splits, n_actions):
    # Select each action's penalty using group-held-out residual predictions.
    q_alpha = np.full(n_actions, 100.0)
    c_alpha = np.full(n_actions, 50.0)
    if splits:
        quality = slice(0, n_actions)
        cost = slice(n_actions, None)
        q_error = np.zeros((len(_QUALITY_ALPHAS), n_actions))
        c_error = np.zeros((len(_COST_ALPHAS), n_actions))
        for fit, val in splits:
            x_fit, x_val, residual, prior = _residual_data(
                x[fit], x[val], kinds[fit], kinds[val], targets[fit],
            )
            y_val = targets[val] - prior
            for section, alphas, error in ((quality, _QUALITY_ALPHAS, q_error),
                                           (cost, _COST_ALPHAS, c_error)):
                for i, alpha in enumerate(alphas):
                    delta = Ridge(alpha=alpha).fit(x_fit, residual[:, section]).predict(x_val)
                    delta -= y_val[:, section]
                    error[i] += np.square(delta, out=delta).sum(axis=0)
        q_alpha = np.asarray(_QUALITY_ALPHAS)[q_error.argmin(axis=0)]
        c_alpha = np.asarray(_COST_ALPHAS)[c_error.argmin(axis=0)]
    x_fit, x_test, residual, prior = _residual_data(x, xt, kinds, test_kinds, targets)
    ridge = Ridge(alpha=np.concatenate((q_alpha, c_alpha)), solver='svd').fit(x_fit, residual)
    return prior + 0.6 * ridge.predict(x_test)


def corrected_policy(train: list, test: list, expert: str) -> Callable:
    """Return a policy for ``(case, get)`` using a complete, paired training grid.

    Every training mode gets a direct action; every other mode can also cascade
    to the fixed expert. Each action uses actual training prices at the matching
    task and repeat, then averages over repeats. The expert's actual training
    mean anchors the cost penalty. Test task IDs only key the prompt-only plan.
    """
    train_tasks = list({case.task_id: case for case in train}.values())
    test_tasks = list({case.task_id: case for case in test}.values())
    kind, prompt = _prompt_features(train_tasks)
    test_kind, test_prompt = _prompt_features(test_tasks)
    by_task = {case.task_id: i for i, case in enumerate(train_tasks)}
    row_task = np.fromiter((by_task[case.task_id] for case in train), dtype=np.intp, count=len(train))
    repeats = np.bincount(row_task)
    groups = np.asarray([case.group for case in train_tasks])
    n_splits = min(5, len(set(groups)))
    splits = (list(GroupKFold(n_splits).split(prompt, groups=groups)) if n_splits > 1 else [])
    row_folds = np.zeros(len(train), dtype=np.intp)
    for i, (_, val) in enumerate(splits):
        # Every repeat of a task and every task in its source group stays together.
        row_folds[np.isin(row_task, val)] = i
    held_out = [np.flatnonzero(row_folds == i) for i in range(n_splits)]
    empty = np.empty(0, dtype=np.intp)
    crossfit = []
    for i, score in enumerate(held_out):
        # With only two groups there is no third partition for calibration.
        j = (i + 1) % n_splits if n_splits >= 3 else -1
        proper = np.flatnonzero((row_folds != i) & (row_folds != j)) if n_splits > 1 else score
        crossfit.append((proper, held_out[j] if j >= 0 else empty, score))
    final_fit = np.flatnonzero(row_folds != 0) if splits else held_out[0]
    final_cal = held_out[0] if splits else empty

    models = sorted(train[0].drafts)
    expert_idx = models.index(expert)
    alternatives = [i for i, model in enumerate(models) if model != expert]
    n_actions = len(models) + len(alternatives)
    y = np.array([[case.truth[m] for case in train] for m in models])
    usd = np.array([[case.api[m] for case in train] for m in models])
    targets = np.empty((len(train_tasks), 2 * n_actions))
    has_tests = np.asarray([case.has_tests for case in train])
    case_prompt = prompt[row_task]

    def aggregate(action, quality, cost):
        targets[:, action] = np.bincount(row_task, weights=quality) / repeats
        targets[:, action + n_actions] = np.bincount(row_task, weights=cost) / repeats

    for i in range(len(models)):
        aggregate(i, y[i], usd[i])
    verifiers: dict[str, _Verifier] = {}
    for action, i in enumerate(alternatives, start=len(models)):
        model = models[i]
        drafts = [case.drafts[model] for case in train]
        valid = np.asarray([draft.valid for draft in drafts], dtype=bool)
        features = np.column_stack((case_prompt, [_draft_features(d, t) for d, t in zip(drafts, has_tests)]))
        accepts = np.empty(len(train), dtype=bool)
        for proper, cal, score in crossfit:
            verifier = _fit_verifier(features, y[i], valid, proper, cal, constant=not splits)
            logits = features[score] @ verifier.weights + verifier.bias
            cutoff = np.where(has_tests[score], verifier.cutoff, max(verifier.cutoff, _NO_TEST_CUTOFF))
            accepts[score] = valid[score] & (logits > cutoff)
        aggregate(action, np.where(accepts, y[i], y[expert_idx]), usd[i] + (~accepts) * usd[expert_idx])
        verifiers[model] = _fit_verifier(features, y[i], valid, final_fit, final_cal, constant=not splits)

    prediction = _predict_actions(prompt, test_prompt, kind, test_kind, targets, splits, n_actions)
    utility = prediction[:, :n_actions]
    np.clip(utility, 0.0, 1.0, out=utility)
    ref_cost = targets[:, n_actions + expert_idx].mean()
    if ref_cost > 0:
        utility -= (_GAMMA / ref_cost) * np.maximum(prediction[:, n_actions:], 0.0)
    width = prompt.shape[1]
    actions = [(m, None) for m in models] + [(models[i], verifiers[models[i]]) for i in alternatives]
    plan = {}
    for case, features, action in zip(test_tasks, test_prompt, utility.argmax(axis=1)):
        first, verifier = actions[action]
        bias = float(features @ verifier.weights[:width] + verifier.bias) if verifier is not None else 0.0
        plan[case.task_id] = first, verifier, bias

    def choose(case, get: Callable[[str], Draft]) -> str:
        first, verifier, bias = plan[case.task_id]
        draft = get(first)
        if verifier is None:
            return first
        if draft.valid:
            cutoff = verifier.cutoff if case.has_tests else max(verifier.cutoff, _NO_TEST_CUTOFF)
            if np.dot(verifier.weights[width:], _draft_features(draft, case.has_tests)) + bias > cutoff:
                return first
        get(expert)
        return expert

    return choose
