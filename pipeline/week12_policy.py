"""Two-call VeriDART-V2. Inference sees only the request and purchased drafts."""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from math import log1p
from pathlib import Path
import re
import textwrap
from typing import Callable

import numpy as np

from .week12_replay import EXPERT, FAST, LITERAL, PROGRAM, THINK

PLAIN = 'qwen3-8b'
ORIGINAL = 'qwen3-4b-original'
KINDS = ('function', 'program', 'literal', 'fragment', 'unknown')
PENALTIES = (0.0, 0.02, 0.06)
_TARGET = re.compile(r'(?m)^\s*([a-zA-Z_]\w*)\s*=.*#\s*put solution in this variable')


@dataclass(frozen=True, slots=True)
class Request:
    prompt: str
    kind: str
    has_tests: bool

    @classmethod
    def parse(cls, prompt: str, has_tests: bool, templates: bool = True):
        if templates and LITERAL.search(prompt):
            kind = 'literal'
        elif has_tests:
            kind = 'program' if templates and PROGRAM.search(prompt) else 'function'
        elif templates and re.search(r'SOLUTION START|put solution in this variable|setup code', prompt, re.I):
            kind = 'fragment'
        else:
            kind = 'unknown'
        return cls(prompt, kind, has_tests)


@dataclass(frozen=True, slots=True)
class Draft:
    code: str
    valid: bool  # syntax and available checks only, never hidden tests
    compile_ok: bool
    truncated: bool
    prompt_tokens: int
    output_tokens: int
    reasoning_tokens: int


@dataclass(frozen=True, slots=True)
class Decision:
    first: str
    second: str
    returned: str
    gain: float


@lru_cache(maxsize=4096)
def _target(prompt: str) -> str:
    match = _TARGET.search(prompt)
    return match[1] if match else ''


@lru_cache(maxsize=32768)
def _syntax(code: str, target: str) -> tuple[bool, bool, bool, bool]:
    # Parse, never execute. A missing binding is evidence, not a grading verdict.
    try:
        tree = ast.parse(textwrap.dedent(code))
    except (ValueError, SyntaxError, RecursionError):
        return False, False, False, False
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    return (True, bool(target and target not in names),
            any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in tree.body),
            any(isinstance(n, ast.Constant) and n.value is Ellipsis for n in ast.walk(tree)))


def evidence(req: Request, draft: Draft) -> tuple[float, ...]:
    parsed, missing, imports, placeholder = _syntax(draft.code, _target(req.prompt))
    return (draft.valid, draft.compile_ok, draft.truncated, parsed, missing, imports, placeholder,
            log1p(len(draft.code)) / 8, log1p(draft.output_tokens) / 10,
            draft.reasoning_tokens / max(1, draft.output_tokens),
            log1p(draft.prompt_tokens) / 8, log1p(len(req.prompt)) / 9)


def initial(req: Request, expert: str, fast: str = FAST) -> str:
    if req.kind in ('program', 'literal') and expert == EXPERT:
        return THINK
    return fast if req.has_tests else expert


def _features(req, draft):
    context = tuple(float(req.kind == k) for k in KINDS)
    ev = evidence(req, draft)
    return (*context, *ev, *(x * draft.valid for x in context),
            *(x * draft.truncated for x in context))


@dataclass
class Linear:
    """Multi-action ridge sufficient statistics, serialized without pickle."""
    weights: np.ndarray
    intercept: np.ndarray

    @classmethod
    def fit(cls, features, targets, regularization):
        x = np.asarray(features, dtype=float)
        y = np.asarray(targets, dtype=float)
        center = x.mean(axis=0)
        x -= center
        gram = x.T @ x
        gram.flat[::len(gram) + 1] += regularization
        weights = np.linalg.solve(gram, x.T @ y)
        return cls(weights, y.mean(axis=0) - center @ weights)

    def __call__(self, features):
        return np.asarray(features) @ self.weights + self.intercept


def _candidate_features(req, draft, model, modes):
    # Only observed evidence from this answer, not the competing answer's price.
    context = [float(req.kind == k) for k in KINDS]
    return (*evidence(req, draft), *(x * (m == model) for m in modes for x in (1, *context)))


def _second_wins(first, other, delta):
    if other.valid != first.valid:
        return other.valid
    if other.compile_ok != first.compile_ok:
        return other.compile_ok
    return delta > 0


@dataclass
class Router:
    modes: tuple[str, ...]
    expert: str
    fast: str
    rank: Linear
    value: Linear
    costs: np.ndarray
    penalty: float
    replace: bool = False
    failure_only: bool = False

    def route(self, req: Request, get: Callable[[str], Draft]) -> Decision:
        first = initial(req, self.expert, self.fast)
        draft = get(first)
        gains = self.value(_features(req, draft))
        costs = self.costs[KINDS.index(req.kind)]
        utility = gains - self.penalty * costs
        utility[self.modes.index(first)] = -np.inf
        if self.failure_only:
            # Same incumbent error score for every action. Compare to a fixed expert.
            fallback = self.expert if first != self.expert else self.fast
            j = self.modes.index(fallback)
            buy = utility[j] > 0.5
        else:
            j = int(utility.argmax())
            buy = utility[j] > 0.02
        # A known failed public check is stronger evidence than a noisy small-sample fit.
        if not draft.valid and first != self.expert:
            j = self.modes.index(self.expert)
        if draft.valid and not buy:
            return Decision(first, '', first, float(gains[j]))
        second = self.modes[j]
        other = get(second)
        delta = self.rank(_candidate_features(req, other, second, self.modes)) - self.rank(
            _candidate_features(req, draft, first, self.modes))
        use_other = self.replace or _second_wins(draft, other, delta)
        return Decision(first, second, second if use_other else first, float(gains[j]))

    def save(self, path: Path):
        path.write_text(json.dumps(asdict(self), default=lambda a: a.tolist(), allow_nan=False), encoding='utf8')

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text(encoding='utf8'))
        for name in ('rank', 'value'):
            data[name] = Linear(**{k: np.asarray(v) for k, v in data[name].items()})
        data['modes'] = tuple(data['modes'])
        data['costs'] = np.asarray(data['costs'])
        return cls(**data)


def fit_routers(train, modes, expert, fast=FAST):
    """Cross-fit the chooser before learning the value of buying each alternative."""
    modes = tuple(modes)
    folds = np.array([c.fold for c in train])
    if len(set(folds)) < 2:
        raise ValueError('Need separate groups for cross-fitting')
    xs, rank_x, labels, prices, starts, valid, compiled = [], [], [], [], [], [], []
    for c in train:
        req = c.request
        start = initial(req, expert, fast)
        starts.append(modes.index(start))
        xs.append(_features(req, c.drafts[start]))
        rank_x.append([_candidate_features(req, c.drafts[m], m, modes) for m in modes])
        labels.append([c.truth[m] for m in modes])
        prices.append([c.api[m] for m in modes])
        valid.append([c.drafts[m].valid for m in modes])
        compiled.append([c.drafts[m].compile_ok for m in modes])
    y, price = np.array(labels), np.array(prices)
    a = np.asarray(rank_x)
    observed = np.empty_like(y, dtype=float)
    for fold in np.unique(folds):
        fit = folds != fold
        rank = Linear.fit(a[fit].reshape(-1, a.shape[-1]), y[fit].ravel(), 5.)
        observed[~fit] = rank(a[~fit])
    rank = Linear.fit(a.reshape(-1, a.shape[-1]), y.ravel(), 5.)
    idx = np.arange(len(train)), np.array(starts)
    delta = y - y[idx][:, None]
    valid, compiled = np.asarray(valid), np.asarray(compiled)
    choose = np.where(valid != valid[idx][:, None], valid,
                      np.where(compiled != compiled[idx][:, None], compiled, observed > observed[idx][:, None]))
    # Prices conditional on the public interface, shrunk toward training means.
    mean = price.mean(axis=0)
    costs = []
    for kind in KINDS:
        subset = price[[c.request.kind == kind for c in train]]
        costs.append((subset.sum(axis=0) + 12 * mean) / (len(subset) + 12))
    normalized = np.array(costs) / mean[modes.index(expert)]
    targets = {'gain': delta * choose, 'replace': delta,
               'failure': np.broadcast_to(1 - y[idx][:, None], y.shape)}
    return {name: Router(modes, expert, fast, rank, Linear.fit(xs, target, 8.), normalized, 0.,
                         replace=name == 'replace', failure_only=name == 'failure')
            for name, target in targets.items()}
