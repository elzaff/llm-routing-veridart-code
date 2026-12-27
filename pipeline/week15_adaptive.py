"""Offline Week 15 profile. Choose a second model and its token ceiling before buying it."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from .week12_data import TINY
from .week12_policy import EXPERT, FAST, ORIGINAL, PLAIN, THINK, Draft, Request
from .week15_cascade import _warning
from .week15_economy import _confirmed, _repair_risk
from .week15_examples import _examples
from .week15_guarded import Guarded
from .week15_policy import Decision, context
from .week15_review import review
from .week15_reviewed import Reviewed, _contract_risk
from .week15_verify import _FENCE, _NO_CALL, _parse


def _literal_start(req, kind):
    """Static inspection only. No execution of a forward prediction prompt."""
    fence = _FENCE.search(req.prompt) if len(req.prompt) <= 16384 else None
    tree = _parse(fence[1]) if fence else None
    if not tree:
        return None
    if kind == 'inverse':
        # Prefer the smaller reasoning model for checkable witnesses. Mapping
        # reconstruction and forbidden execution stay with the expert first.
        if _NO_CALL.search(req.prompt) or any(isinstance(n, (ast.Dict, ast.DictComp)) or
                isinstance(n, ast.Attribute) and n.attr in ('items','keys','values','get') for n in ast.walk(tree)):
            return EXPERT
        return THINK
    for node in ast.walk(tree):
        if isinstance(node, ast.FormattedValue) or (isinstance(node, ast.Attribute) and
                node.attr in ('center','format','ljust','rjust','zfill')):
            return EXPERT
    return None


def _guarded_slice(tree):
    # Look for an explicit full-window check dominating a slice, e.g.
    # if pos + width <= len(buf): consume(buf[pos:pos+width]).
    for branch in ast.walk(tree):
        if not isinstance(branch, ast.If):
            continue
        match branch.test:
            case ast.Compare(left=end, ops=[ast.LtE()], comparators=[ast.Call(
                    func=ast.Name(id='len'), args=[ast.Name(id=seq)])]):
                for stmt in branch.body:
                    for node in ast.walk(stmt):
                        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                                and node.value.id == seq and isinstance(node.slice, ast.Slice)
                                and node.slice.upper is not None and ast.dump(node.slice.upper) == ast.dump(end)):
                            return True
    return False


def _risk(req, draft, kind):
    warning = _warning(req, draft, kind)
    if warning:
        return warning[0]
    risk = _contract_risk(req.prompt, draft.code)
    if risk:
        return risk
    if kind == 'repair':
        risk = _repair_risk(req.prompt, draft.code)
        if risk == 'unchanged_formula':
            # A multi-branch edit need not change every return expression.
            before = _parse(_FENCE.search(req.prompt)[1])
            after = _parse(draft.code)
            old = {ast.dump(n) for n in ast.walk(before) if isinstance(n, ast.Return)}
            if len(old) > 1 and any(isinstance(n, ast.Return) and ast.dump(n) not in old for n in ast.walk(after)):
                return ''
        if risk == 'patch_boundary':
            block = _FENCE.search(req.prompt)
            before = _parse(block[1])
            after = _parse(draft.code)
            if (before and after and _guarded_slice(after) and not _guarded_slice(before)
                    and re.search(r'\b(short|incomplete|partial|trailing)\b', req.prompt[:block.start()], re.I)):
                return ''
        return risk
    if re.search(r'\b(?:same|equal|tie[s]?)\b[^.\n]{0,100}\b(?:first|last)\b', req.prompt, re.I):
        return 'tie_break'
    if re.search(r'\b(?:ordered by|first[- ]seen|most recent|stable order)\b', req.prompt, re.I):
        return 'order_depends_on_history'
    if re.search(r'\bnested\b', req.prompt, re.I):
        return 'nested_structure'
    return ''


@dataclass(frozen=True, slots=True)
class Budget:
    """Output tokens including reasoning. None means the original endpoint cap."""
    advisory: int | None = None
    rescue: int | None = None

    def __post_init__(self):
        for value in (self.advisory, self.rescue):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError('Expected a positive output budget')

    def limit(self, mode: str, first: Draft):
        if not mode.endswith('-think'):
            return None
        return self.advisory if first.valid and not first.truncated and first.code.strip() else self.rescue


class _Interrupted(Exception):
    pass


_LARGE_BOUND = re.compile(r'(?:<=|≤|\\leq?|\bat most\b|\bup to\b)\s*(?:\d+(?:\.\d+)?\s*(?:\\times|[×*])\s*)?'
                          r'(?:10\s*(?:\^|\*\*)\s*\{?(?:[5-9]|[1-9]\d+)\b|[1-9]\d{5,}\b)', re.I)


def _repeated_range(prompt, code):
    """Quadratic risk: identical, nonconstant range on two nested loops.

    A large bound is only a hint, not proof that the loop reaches it. Never
    evaluate expressions, even if the bounds look like simple arithmetic.
    """
    if not _LARGE_BOUND.search(prompt):
        return False
    tree = _parse(code)
    if not tree:
        return False
    for node in ast.walk(tree):
        if not (isinstance(node, ast.For) and isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Name) and node.iter.func.id == 'range'):
            continue
        if not any(isinstance(n, ast.Name) for arg in node.iter.args for n in ast.walk(arg)):
            continue
        for stmt in node.body:
            if (isinstance(stmt, ast.For) and isinstance(stmt.iter, ast.Call)
                    and ast.dump(stmt.iter) == ast.dump(node.iter)):
                return True
    return False


def _program(req, get, menu):
    first = get(FAST)
    warning = _warning(req, first, 'program')
    risk = warning[0] if warning else _contract_risk(req.prompt, first.code)
    if not risk and _repeated_range(req.prompt, first.code):
        risk = 'quadratic_range'
    if not risk:
        return Decision(FAST, '', FAST, None, None, 'accept_first')
    # Long outputs may exhaust the parser, not the tests. Try another direct
    # decoder instead of spending a full reasoning trace on a size signal.
    second = EXPERT
    if first.truncated or risk == 'review_limit':
        second = next((m for m in (ORIGINAL, PLAIN) if m in menu), EXPERT)
    other = get(second)
    winner = FAST if _warning(req, other, 'program') else second
    return Decision(FAST, second, winner, None, None, risk)


class Adaptive(Reviewed):
    """Pure selection; one or two calls. Full-budget get(mode) remains supported."""

    def route(self, req, get, *, allowed=None):
        menu = tuple(m for m in self.modes if allowed is None or m in allowed)
        kind = context(req)
        if len(menu) < 2 or EXPERT not in menu:
            return super().route(req, get, allowed=menu)
        if kind in ('forward','inverse') and THINK in menu:
            start = _literal_start(req, kind)
            if start == EXPERT:
                return Guarded().route(req, get, allowed=menu)
            if start == THINK:
                draft = get(THINK)
                warning = _warning(req, draft, kind)
                if not warning:
                    return Decision(THINK, '', THINK, None, None, 'small_witness')
                other = get(EXPERT)
                chosen = THINK if _warning(req, other, kind) else EXPERT
                return Decision(THINK, EXPERT, chosen, None, None, warning[0])
        if kind == 'program' and req.has_tests and FAST in menu:
            return _program(req, get, menu)
        examples = None
        checked = req
        if kind == 'unknown' and len(req.prompt) <= 16384 and FAST in menu:
            examples = _examples(req.prompt)
            if examples:
                checked = Request.parse(req.prompt, True)
                kind = context(checked)
        if FAST not in menu or not checked.has_tests or kind not in ('function','repair'):
            return super().route(req, get, allowed=menu)

        first = get(FAST)
        reason = _risk(checked, first, kind)
        if not reason and examples and not _confirmed(examples, first.code):
            reason = 'unconfirmed_examples'
        if not reason:
            return Decision(FAST, '', FAST, None, None, 'accept_first')
        # A different direct interpretation can repair collection semantics
        # without paying for another trace. Only use it with executable checks.
        # Padding and missing-value semantics need more than a different
        # collection interpretation: prefer reasoning on sentinel contracts.
        simple = req.has_tests and TINY in menu and not re.search(
            r'\b(?:None|missing|null|sentinel|padding)\b', req.prompt, re.I)
        alternative = review(checked, first, kind) if simple else None
        second = alternative[1] if alternative and alternative[1] in menu else EXPERT
        other = get(second)
        # A real public pass beats an inferred metamorphic relation when
        # the incumbent demonstrably failed the caller's own tests.
        warning = _warning(checked, other, kind)
        rescue = (req.has_tests and not first.valid and other.valid and not other.truncated
                  and warning and warning[0] == 'metamorphic_violation')
        accept = (not warning or rescue) and (not examples or _confirmed(examples, other.code))
        return Decision(FAST, second, second if accept else FAST, None, None, reason)

    def route_budgeted(self, req, buy, budget: Budget, *, allowed=None):
        """buy(mode, max_tokens) returns a completed draft or None on interruption.

        Never inspect a late answer, not even its syntax or eventual grade. The
        first call uses the original cap; an interrupted retry retains the first.
        """
        first = None
        initial = None

        def get(mode):
            nonlocal first, initial
            limit = None if initial is None else budget.limit(mode, initial)
            draft = buy(mode, limit)
            if draft is None:
                if limit is None:
                    raise ValueError('Missing uncapped purchase')
                raise _Interrupted(mode)
            if limit is not None:
                if draft.output_tokens > limit:
                    raise ValueError('Purchase exceeded its token limit')
                if draft.output_tokens == limit:
                    raise _Interrupted(mode)
            if initial is None:
                first, initial = mode, draft
            return draft

        try:
            return self.route(req, get, allowed=allowed)
        except _Interrupted as stop:
            return Decision(first, stop.args[0], first, None, None, 'retry_budget_exhausted')
