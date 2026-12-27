"""Economy: a direct, testable draft before a long reasoning call."""
from __future__ import annotations

import ast
import re
from textwrap import dedent

from .week12_policy import EXPERT, FAST, PLAIN, THINK, Request
from .week13_verify import _monty_pool
from .week15_cascade import _warning
from .week15_examples import _examples
from .week15_guarded import Guarded
from .week15_policy import Decision, context
from .week15_verify import _FENCE, _portable

_ORDER = re.compile(r'\b(order(?:ed|ing)?|consecutive|stable|empty|ties|recent|duplicates?)\b', re.I)


def _repair_risk(prompt, code):
    # One happy-path example often misses a no-op patch or an unchanged formula
    # behind a new early return. Do not treat copied simple names as formulas.
    block = _FENCE.search(prompt)
    if not block or len(code) > 16384:
        return 'unverified_patch'
    if _ORDER.search(prompt[:block.start()]) or re.search(r'#.*\b(?:wrong|buggy)\b', code, re.I):
        return 'patch_boundary'
    try:
        before = ast.parse(dedent(block[1]))
        after = ast.parse(dedent(code))
    except (SyntaxError, RecursionError, ValueError):
        return 'unverified_patch'
    if ast.dump(before) == ast.dump(after):
        return 'unchanged_patch'
    formulas = {ast.dump(n.value) for n in ast.walk(before) if isinstance(n, ast.Return)
                and isinstance(n.value, (ast.BinOp, ast.Call, ast.DictComp, ast.ListComp))}
    if formulas and any(isinstance(n, ast.Return) and n.value is not None and ast.dump(n.value) in formulas
                        for n in ast.walk(after)):
        return 'unchanged_formula'
    return ''


def _iterative_trace(prompt):
    # Parse only. A forward prediction must never call the supplied function.
    fence = _FENCE.search(prompt)
    if not fence or len(fence[1]) > 16384:
        return False
    try:
        tree = ast.parse(dedent(fence[1]))
    except (SyntaxError, RecursionError, ValueError):
        return False
    return any(isinstance(n, (ast.For, ast.While, ast.comprehension))
               or isinstance(n, ast.FunctionDef) and n.name != 'f' for n in ast.walk(tree))


def _confirmed(examples, code):
    """Chat has no evaluator. Require a positive sandbox result, not absence of errors."""
    if len(code) > 16384:
        return False
    name, pairs = examples
    try:
        from pydantic_monty import MontyError
    except ImportError:
        return False
    try:
        pool = _monty_pool()
        if pool is None:
            return False
        with pool.checkout(limits={'max_memory': 2_000_000, 'max_recursion_depth': 40,
                                   'max_feed_duration_secs': 0.10}) as session:
            values = session.feed_run(f'{code}\n[{name}(*args) for args in _public_cases]',
                                      inputs={'_public_cases': [args for args, _ in pairs]})
    except (MontyError, OSError, TimeoutError, ValueError, TypeError, OverflowError, RecursionError):
        return False
    return (type(values) is list and len(values) == len(pairs) and _portable(values)
            and all(value == expected for value, (_, expected) in zip(values, pairs, strict=True)))


class Economy(Guarded):
    def route(self, req: Request, get, *, allowed=None) -> Decision:
        menu = tuple(m for m in self.modes if allowed is None or m in allowed)
        kind = context(req)
        examples = None
        if kind == 'unknown' and len(req.prompt) <= 16384 and FAST in menu:
            examples = _examples(req.prompt)
            if examples:
                kind = context(Request.parse(req.prompt, True))
        if kind in ('function', 'repair', 'program') and (req.has_tests or examples):
            first = FAST
        elif kind == 'forward' and _iterative_trace(req.prompt):
            first = THINK
        else:
            first = None
        if first not in menu or len(menu) < 2:
            return super().route(req, get, allowed=menu)

        draft = get(first)
        # For chat the explicit probe replaces the weak, mismatch-only check.
        checked = Request.parse(req.prompt, True) if examples else req
        warning = _warning(checked, draft, kind)
        reason = warning[0] if warning else ''
        if not reason and examples and not _confirmed(examples, draft.code):
            reason = 'unconfirmed_examples'
        if not reason and kind == 'repair':
            reason = _repair_risk(req.prompt, draft.code)
        if not reason and kind == 'function' and draft.output_tokens > 128 and _ORDER.search(req.prompt):
            reason = 'ordering_or_boundary'
        if not reason:
            return Decision(first, '', first, None, None, 'accept_first')

        # A long direct attempt hit the cap. Use a second direct interpretation
        # instead of funding another long trace for a low-yield retry.
        preferred = PLAIN if kind == 'program' and draft.truncated else EXPERT
        second = next(m for m in (preferred, *menu) if m in menu and m != first)
        other = get(second)
        accept = not _warning(checked, other, kind) and (not examples or _confirmed(examples, other.code))
        return Decision(first, second, second if accept else first, None, None, reason)
