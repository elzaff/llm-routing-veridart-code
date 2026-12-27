"""VeriDART V3. Fit a small action table offline; never score an unpaid draft online."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
from statistics import fmean, pstdev
from typing import Callable

from .week12_contract import _FIX
from .week12_literal import solve_literal
from .week12_policy import Draft, EXPERT, FAST, ORIGINAL, PLAIN, Request, initial
from .week13_verify import inspect_draft

# Expected net passes per request minus 0.4 pp per extra dollar/1k and
# one tenth of the within-problem SD. Fixed before replay, no test-fold tuning.
PRICE = 0.004
RISK = 0.10


@dataclass(frozen=True, slots=True)
class Choice:
    first: str
    second: str = ''
    take_second: bool = False  # model name alone cannot identify a retry winner
    state: str = 'clean'
    flags: tuple[str, ...] = ()
    answer: str = ''

    @property
    def returned(self):
        return 'literal_tool' if self.answer else self.second if self.take_second else self.first


def start(req: Request, expert: str) -> str:
    if expert == EXPERT and req.kind == 'function' and _FIX.search(req.prompt):
        return ORIGINAL
    return initial(req, expert)


@lru_cache(maxsize=8192)
def evidence(req: Request, draft: Draft, check: str):
    if not draft.valid:
        return ('cut' if draft.truncated else 'failed'), ()
    flags = inspect_draft(req, draft, metamorphic=check == 'full') if check != 'off' else ()
    return ('flagged' if flags else 'clean'), flags


def prefer(first: Draft, flags: tuple, other: Draft, other_flags: tuple) -> bool:
    # Keep the incumbent on ties, including when both fail an unsupported check.
    def quality(draft, issues):
        return draft.valid, draft.compile_ok, -len(issues), not draft.truncated
    return quality(other, other_flags) > quality(first, flags)


def key(req, first, state):
    return f'{req.kind}/{first}/{state}'


def _fallback(first, expert):
    if first != expert:
        return expert
    return PLAIN if expert == EXPERT else FAST


@dataclass(frozen=True)
class Router:
    expert: str
    actions: dict[str, str]
    check: str = 'full'
    retry_only: bool = False

    def route(self, req: Request, get: Callable[[str], Draft], *, hybrid=True) -> Choice:
        """get always purchases a fresh draw, including for the same model."""
        if hybrid and req.kind == 'literal' and (answer := solve_literal(req.prompt)):
            return Choice('', state='tool', answer=answer)
        first = start(req, self.expert)
        draft = get(first)
        state, flags = evidence(req, draft, self.check)
        if state == 'clean':
            return Choice(first)
        second = first if self.retry_only else self.actions.get(
            key(req, first, state), _fallback(first, self.expert))
        if not second:
            return Choice(first, state=state, flags=flags)
        other = get(second)
        _, issues = evidence(req, other, self.check)
        return Choice(first, second, prefer(draft, flags, other, issues), state, flags)

    def guard(self, req: Request, prior: Choice, get: Callable[[str], Draft]) -> Choice:
        """Replay the prior purchases; add a check only to accepted single drafts.

        In a live wrapper, get must return cached drafts for prior purchases.
        Never retry a tool answer, a public failure or a two-call decision.
        """
        if prior.answer:
            return prior
        first = get(prior.first)
        if prior.second:
            get(prior.second)
            return prior
        state, flags = evidence(req, first, self.check)
        if state != 'flagged':
            return prior
        second = _fallback(prior.first, self.expert)
        other = get(second)
        _, issues = evidence(req, other, self.check)
        return Choice(prior.first, second, prefer(first, flags, other, issues), state, flags)

    def save(self, path: Path):
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + '\n', encoding='utf8')

    @classmethod
    def load(cls, path: Path):
        return cls(**json.loads(path.read_text(encoding='utf8')))


def _observations(draws, modes, expert, check, paired_only):
    """Reduce alternative draws to one distribution per observed first draft."""
    req = draws[0].request
    first = start(req, expert)
    for i, case in enumerate(draws):
        draft = case.drafts[first]
        state, flags = evidence(req, draft, check)
        if state == 'clean':
            continue
        for model in modes:
            alternatives = draws
            if paired_only:
                alternatives = [draws[(i + int(model == first)) % len(draws)]]
            changes, prices = [], []
            for other in alternatives:
                if model == first and other is case:
                    continue
                alt = other.drafts[model]
                _, issues = evidence(req, alt, check)
                switch = prefer(draft, flags, alt, issues)
                changes.append((other.truth[model] - case.truth[first]) if switch else 0)
                prices.append(1000 * other.api[model])
            yield key(req, first, state), model, (
                changes.count(1) / len(changes), changes.count(-1) / len(changes),
                fmean(prices), pstdev(changes))


def fit(cases, modes, expert=EXPERT, *, check='full', paired_only=False, risk=RISK):
    """Each problem has equal total weight before conditioning on a gate state.

    All folds use identical repeat counts. Cross-model pairs include all R²
    combinations; retries use R(R-1). Never interpret pairs as independent tasks.
    """
    tasks = defaultdict(list)
    for case in cases:
        tasks[case.task_id].append(case)
    repeats = len(next(iter(tasks.values())))
    if repeats < 2:
        raise ValueError('Complementarity needs repeated draws')
    bins = defaultdict(list)
    for draws in tasks.values():
        draws.sort(key=lambda c: c.run_id)
        if [c.run_id for c in draws] != list(range(repeats)) or len({c.fold for c in draws}) != 1:
            raise ValueError('Missing, duplicate or split repeats')
        for state, model, stats in _observations(draws, modes, expert, check, paired_only):
            bins[state, model].append(stats)
    scores, report = defaultdict(dict), []
    for (state, model), observations in sorted(bins.items()):
        fix, harm, price, sd = map(fmean, zip(*observations))
        _, first, trigger = state.split('/')
        fallback = _fallback(first, expert)
        # Two problem-equivalents of weak prior evidence for the old fallback.
        # On truncation, no prior rescue: two reasoning models often both time out.
        n = len(observations) / repeats
        prior = 0.25 if model == fallback and trigger != 'cut' else 0.
        value = (n * (fix - harm - risk * sd) + 2 * prior) / (n + 2) - PRICE * price
        scores[state][model] = value
        report.append(dict(state=state, model=model, first_draws=len(observations),
                           fix=fix, harm=harm, api_usd_1k=price, sd=sd, utility=value))
    actions = {}
    for state, values in scores.items():
        best = max(values, key=values.get)
        actions[state] = best if values[best] > 0 else ''
    return Router(expert, actions, check), report
