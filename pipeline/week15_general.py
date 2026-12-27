"""Week 15 model-neutral router. Only training needs LightGBM; serving reads JSON."""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from math import exp, inf, log1p
import re
from textwrap import dedent

import numpy as np

from .week12_policy import evidence
from .week15_policy import Decision, context, issues, _quality

KINDS = ('function', 'program', 'fragment', 'repair', 'inverse', 'forward', 'unknown')
WORDS = re.compile(r'[a-zA-Z_]\w*')
FORMAT = 'week15-general-v1'


@lru_cache(maxsize=2048)
def prompt_vector(req):
    text = req.prompt
    words = WORDS.findall(text.lower())
    return (log1p(len(text)), log1p(text.count('\n')), log1p(len(set(words))),
            log1p(sum(c.isdigit() for c in text)), log1p(text.count('(')), int(req.has_tests))


@lru_cache(maxsize=8192)
def features(req, draft):
    """No source ID, model identifier, hidden verdict or unpurchased draft."""
    kind = context(req)
    names, nodes, branches, calls, loops = set(), 0, 0, 0, 0
    if draft.compile_ok and len(draft.code) <= 65536:
        try:
            tree = ast.parse(dedent(draft.code))
        except (ValueError, SyntaxError, RecursionError):
            tree = None
        if tree:
            for node in ast.walk(tree):
                nodes += 1
                branches += isinstance(node, (ast.If, ast.IfExp, ast.BoolOp, ast.Try))
                loops += isinstance(node, (ast.For, ast.While, ast.comprehension))
                calls += isinstance(node, ast.Call)
                if isinstance(node, ast.Name):
                    names.add(node.id.lower())
                elif isinstance(node, ast.Attribute):
                    names.add(node.attr.lower())
    overlap = len(names.intersection(WORDS.findall(req.prompt.lower()))) / max(1, len(names))
    return (*prompt_vector(req), *(kind == k for k in KINDS), *evidence(req, draft),
            log1p(nodes), log1p(branches), log1p(loops), log1p(calls), overlap,
            bool(issues(req, draft, True)))


def _logistic(score):
    return 1 / (1 + exp(-max(-40., min(40., score))))


def predict(head, x):
    total = head['bias']
    for node in head['trees']:
        while isinstance(node, list):
            i, threshold, left, right = node
            node = left if x[i] <= threshold else right
        total += node
    return _logistic(head['slope'] * total + head['offset'])


@dataclass(frozen=True, slots=True)
class GeneralDecision(Decision):
    ood: bool
    certain: bool
    repair: float
    harm: float
    distance: float | None
    second_risk: float | None


@dataclass
class GeneralRouter:
    profiles: dict
    heads: dict
    support: dict
    risk_cut: float
    distance_cut: float
    price_weight: float = 0.001  # cost per 1,000, expressed in pass-probability units

    @property
    def modes(self):
        return tuple(self.profiles)

    def save(self, path):
        data = dict(format=FORMAT, **asdict(self))
        path.write_text(json.dumps(data, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf8')

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding='utf8'))
        if data.pop('format', None) != FORMAT:
            raise ValueError('Expected Week 15 generalization policy')
        return cls(**data)

    def distance(self, req):
        region = self.support.get(context(req))
        if not region:
            return inf
        center, scale = region
        return max(abs(v - c) / s for v, c, s in zip(prompt_vector(req), center, scale, strict=True))

    def _value(self, m, kind):
        profile = self.profiles[m][kind]
        return profile[0] - self.price_weight * profile[1]

    def start(self, req, menu):
        kind = context(req)
        return max(menu, key=lambda m: self._value(m, kind))

    def route(self, req, get, *, allowed=None, first_model='', guard=True):
        menu = self.modes if allowed is None else tuple(m for m in self.modes if m in allowed)
        if not menu or first_model and first_model not in menu:
            raise ValueError('No eligible model for this policy')
        kind = context(req)
        first = first_model or self.start(req, menu)
        draft = get(first)
        problems = issues(req, draft, True)
        x = (*features(req, draft), *self.profiles[first][kind])
        risk = predict(self.heads['risk'], x)
        distance = self.distance(req)
        ood = distance > self.distance_cut
        # Split-conformal label set: include correct if risk <= q, error if 1-risk <= q.
        correct, error = risk <= self.risk_cut, 1 - risk <= self.risk_cut
        certain = correct != error
        conservative = guard and (ood or not certain)
        repair = harm = gain = 0.
        second_risk = None

        def result(reason, second='', switch=False):
            return GeneralDecision(first, second, second if switch else first, risk, gain, reason,
                                   ood, certain, repair, harm, None if distance == inf else distance, second_risk)

        if len(menu) == 1:
            return result('single_model')
        if conservative and not problems:
            return result('ood_stop' if ood else 'uncertain_stop')
        if guard and correct and not problems:
            return result('confident_stop')
        alternatives = [m for m in menu if m != first]

        def estimate(model):
            p = self.profiles[model][kind]
            pair = (*x, *p)
            fix = predict(self.heads['repair'], pair)
            loss = predict(self.heads['harm'], pair)
            # Separate binary heads can overstate total probability of a change.
            norm = max(1., fix + loss)
            return (fix - loss) / norm - self.price_weight * p[1], fix / norm, loss / norm

        if conservative:
            # Preserve a public-check cascade for unfamiliar requests. No soft overrides.
            second = self.start(req, alternatives)
            gain, repair, harm = estimate(second)
        else:
            second, (gain, repair, harm) = max(((m, estimate(m)) for m in alternatives), key=lambda a: a[1][0])
            if gain <= 0:
                return result('nonpositive_gain')
        other = get(second)
        defects = issues(req, other, True)
        second_risk = predict(self.heads['risk'], (*features(req, other), *self.profiles[second][kind]))
        a, b = _quality(draft, problems), _quality(other, defects)
        switch = b > a or (not conservative and a == b and not defects and second_risk < risk)
        return result('public_fallback' if conservative else 'positive_gain', second, switch)


def fit_general(cases, modes, *, held_model=None):
    from .week15_learn import train
    return train(cases, tuple(modes), held_model)
