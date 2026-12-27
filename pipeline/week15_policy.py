"""Pure, two-purchase router. Only the offline calibrator sees labels or prices.

Learn ordered pairs rather than ranking models on unconditional pass rate alone.
The runtime can reject a draft but can never synthesize or edit an answer.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from math import isfinite
from pathlib import Path
from typing import Callable

import numpy as np

from .week12_contract import _FIX
from .week12_policy import Draft, Linear, Request, evidence
from .week13_verify import inspect_draft
from .week15_examples import contradicts_example
from .week15_review import review
from .week15_verify import flags


@dataclass(frozen=True, slots=True)
class Decision:
    first: str
    second: str
    returned: str
    risk: float
    gain: float
    reason: str


def context(req: Request) -> str:
    if req.kind == 'literal':
        return 'inverse' if 'ARGS = <value>' in req.prompt else 'forward'
    if req.kind == 'function' and _FIX.search(req.prompt):
        return 'repair'
    return req.kind


@lru_cache(maxsize=8192)
def issues(req: Request, draft: Draft, verify: bool) -> tuple[str, ...]:
    if not draft.valid:
        return ('cut' if draft.truncated else 'syntax' if not draft.compile_ok else 'failed',)
    prior = inspect_draft(req, draft)
    if not verify:
        return prior
    observed = prior + flags(req, draft)
    if not observed and req.kind == 'unknown' and contradicts_example(req.prompt, draft.code):
        return ('public_example_mismatch',)
    return observed


def _features(req, draft, problems):
    base = evidence(req, draft)
    # No generated text embedding, task identifier, or unpurchased output length.
    return (*base, bool(problems), bool(problems and draft.valid),
            draft.output_tokens > 4096, draft.reasoning_tokens > 0)


def _state(draft, problems):
    if not problems:
        return 'clear'
    return 'flag' if draft.valid else 'cut' if draft.truncated else 'fail'


def _quality(draft, problems):
    return (draft.valid, draft.compile_ok, -len(problems), not draft.truncated)


@dataclass(frozen=True)
class Router:
    modes: tuple[str, ...]
    tables: dict
    weights: tuple[float, ...]
    verify: bool = True
    margin: float = 0.06
    price_weight: float = 0.001
    # Optional incumbent pair per public contract. Custom calibrations need
    # not know any Qwen identifiers. Small samples should not evict a prior.
    anchors: dict[str, list[str]] | None = None
    # Opt-in only: preserve the frozen Week 15 policy and custom calibrations.
    contract_review: bool = False

    def save(self, path: Path):
        path.write_text(json.dumps(dict(version=1, **asdict(self)), allow_nan=False, separators=(',', ':')) + '\n',
                        encoding='utf8')

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text(encoding='utf8'))
        if data.pop('version') != 1:
            raise ValueError('Unsupported pure router version')
        for key in ('modes', 'weights'):
            data[key] = tuple(data[key])
        return cls(**data)

    def _risk(self, req, draft, problems, row):
        deviation = sum(w * x for w, x in zip(self.weights, _features(req, draft, problems), strict=True))
        return min(1., max(0., row['risk'] + deviation - row['center']))

    def route(self, req: Request, get: Callable[[str], Draft], *, allowed: tuple[str, ...] | None = None,
              first_model: str = '', force_fallback: str = '', soft=True) -> Decision:
        menu = self.modes if allowed is None else tuple(m for m in self.modes if m in allowed)
        if not menu or (first_model and first_model not in menu) or (force_fallback and force_fallback not in menu):
            raise ValueError('No eligible model for this policy')
        table = self.tables.get(context(req), self.tables['*'])
        # First stage is a joint ranking: include the cost and net rescues of
        # a second model on observable failures only. No test-time lookahead.
        def value(m):
            row = table[m]
            utility = row['pass'] - self.price_weight * row['cost']
            gain = max((row['pair'][j]['gain'] - self.price_weight * row['pair'][j]['cost']
                        for j in menu if m != j), default=0.)
            return utility + max(0., gain), row['pass']

        preferred, backup = (self.anchors or {}).get(context(req), ('', ''))
        first = first_model or max(menu, key=value)
        if not first_model and preferred in menu and preferred != first:
            if value(first)[0] - value(preferred)[0] <= 1 / table[preferred]['support']**0.5:
                first = preferred
        draft = get(first)
        problems = issues(req, draft, self.verify)
        row = table[first]
        state = _state(draft, problems)
        band = row['states'][state]
        risk = self._risk(req, draft, problems, band)
        if len(menu) == 1:
            return Decision(first, '', first, risk, 0., 'single_model')
        alternatives = [m for m in menu if m != first]

        def benefit(m):
            pair = band['alternatives'][m]
            return pair['gain'] - self.price_weight * pair['cost']

        other = max(alternatives, key=benefit)
        if preferred == first and backup in alternatives:
            if benefit(other) - benefit(backup) <= 1 / max(1, band['support'])**0.5:
                other = backup
        warning = None
        if self.contract_review and self.verify and (not problems or problems == ('failed',)):
            warning = review(req, draft, context(req))
            if warning and warning[1] in alternatives:
                other = warning[1]
        if force_fallback in alternatives:
            other = force_fallback
        gain = band['alternatives'][other]['gain']
        if warning:
            challenger = get(other)
            # Preserve public-test precedence over heuristic warnings. When
            # both pass, require an independently clean replacement.
            if draft.valid:
                switch = not issues(req, challenger, self.verify) and not review(req, challenger, context(req))
            else:
                switch = challenger.valid
            return Decision(first, other, other if switch else first, risk, gain, 'review:' + warning[0])
        # A draft passing public checks is not necessarily correct. Buy a
        # challenger only if estimated upside exceeds the switching margin.
        uplift = risk - (1 - table[other]['pass'])
        if not problems and (not soft or risk < 0.5 or uplift - self.price_weight * table[other]['cost'] <= self.margin):
            return Decision(first, '', first, risk, 0., 'accept')
        challenger = get(other)
        defects = issues(req, challenger, self.verify)
        old, new = _quality(draft, problems), _quality(challenger, defects)
        switch = new > old
        if new == old and not problems:
            second_band = table[other]['states'][_state(challenger, defects)]
            switch = self._risk(req, challenger, defects, second_band) + self.margin < risk
        reason = '|'.join(problems) if problems else 'estimated_risk'
        return Decision(first, other, other if switch else first, risk, gain if problems else uplift, reason)


@dataclass(frozen=True, slots=True)
class Observation:
    request: Request
    drafts: dict[str, Draft]
    truth: dict[str, int]
    api: dict[str, float]
    latency_ms: dict[str, float] | None = None
    group: str = ''


def fit(samples, modes, *, verify=True, price_weight=0.001) -> Router:
    """Fit from a complete menu per logged draw. Training prices in USD/request."""
    modes = tuple(modes)
    if not modes or len(modes) != len(set(modes)) or not all(isinstance(m, str) and m for m in modes):
        raise ValueError('Need distinct nonempty model IDs')
    groups = defaultdict(list)
    features, outcomes, costs, quality, states, sources = [], [], [], [], [], []
    for i, sample in enumerate(samples):
        req = sample.request
        groups[context(req)].append(i)
        sources.append(getattr(sample, 'group', None) or req.prompt)
        if any(m not in sample.drafts or sample.truth.get(m) not in (0, 1)
               or not isfinite(sample.api.get(m, float('nan'))) or sample.api[m] < 0 for m in modes):
            raise ValueError('Incomplete or invalid calibration menu')
        drafts = [sample.drafts[m] for m in modes]
        problems = [issues(req, d, verify) for d in drafts]
        features.append([_features(req, d, p) for d, p in zip(drafts, problems)])
        outcomes.append([sample.truth[m] for m in modes])
        costs.append([sample.api[m] * 1000 for m in modes])
        states.append([_state(d, p) for d, p in zip(drafts, problems)])
        quality.append([_quality(d, p) for d, p in zip(drafts, problems)])
    if not features:
        raise ValueError('Empty calibration set')
    x, y, price = np.asarray(features, float), np.asarray(outcomes, float), np.asarray(costs, float)
    status = np.asarray(states)
    # Shared ridge residual corrects the empirical probabilities within each
    # model / request type / evidence state, not cross-model difficulty.
    centered = np.zeros_like(x)
    residual = np.zeros_like(y)
    bands = ('clear', 'flag', 'fail', 'cut')
    for group in groups.values():
        for j in range(len(modes)):
            for state in bands:
                idx = np.asarray(group)[status[group, j] == state]
                if len(idx):
                    centered[idx, j] = x[idx, j] - x[idx, j].mean(axis=0)
                    residual[idx, j] = y[idx, j].mean() - y[idx, j]
    weights = Linear.fit(centered.reshape(-1, x.shape[-1]), residual.ravel(), 12.).weights
    deviation = x @ weights
    tables = {}
    groups['*'] = list(range(len(x)))
    for name, group in groups.items():
        table = tables[name] = {}
        support = len({sources[i] for i in group})
        for j, model in enumerate(modes):
            row = table[model] = {'cost': price[group, j].mean(), 'pass': y[group, j].mean(),
                                  'states': {}, 'pair': {}, 'support': support}
            for state in bands:
                idx = np.asarray(group)[status[group, j] == state]
                n = len(idx)
                band = row['states'][state] = dict(n=n, support=len({sources[i] for i in idx}), alternatives={},
                    risk=(n - y[idx, j].sum() + 2 * (state != 'clear')) / (n + 2),
                    center=deviation[idx, j].mean() if n else 0.)
                for k, alt in enumerate(modes):
                    if j == k:
                        continue
                    # Pair outcomes include losses. Weak back-off toward a
                    # model's unconditional success when this state is rare.
                    switch = np.asarray([quality[i][k] > quality[i][j] for i in idx], dtype=bool)
                    delta = (y[idx, k] - y[idx, j]) * switch
                    prior = y[group, k].mean() if state != 'clear' else 0.
                    gain = (delta.sum() + 6 * prior) / (n + 6)
                    cost = (price[idx, k].sum() + 6 * price[group, k].mean()) / (n + 6)
                    band['alternatives'][alt] = dict(gain=gain, cost=cost)
                    if state != 'clear':
                        pair = row['pair'].setdefault(alt, dict(gain=0., cost=0.))
                        pair['gain'] += delta.sum() / len(group)
                        pair['cost'] += price[idx, k].sum() / len(group)
    return Router(modes, tables, tuple(weights), verify, price_weight=price_weight)
