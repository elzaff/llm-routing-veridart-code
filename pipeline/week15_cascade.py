"""Training-free Qwen cascade. Public evidence only; no answer synthesis."""
from __future__ import annotations

import ast
import re
from textwrap import dedent

from .week12_policy import EXPERT, FAST, ORIGINAL, PLAIN, THINK, Draft, Request
from .week15_policy import Decision, context, issues
from .week15_review import review


_EMPTY = re.compile(r'\bempty\b', re.I)


def _negative_zero(req: Request, draft: Draft) -> bool:
    """Warn on unguarded -len(x) slice bounds when empty inputs are in scope.

    -0 indexes from the beginning, not the end. Abstain on evidence of a
    separate truth/length check. This is a warning, not a proof of failure.
    """
    if not _EMPTY.search(req.prompt) or len(draft.code) > 16384 or '-len' not in draft.code.replace(' ', ''):
        return False
    try:
        tree = ast.parse(dedent(draft.code))
    except (SyntaxError, ValueError, RecursionError):
        return False
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        guarded = set()
        bounds = set()
        for node in ast.walk(fn):
            if isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert)):
                if isinstance(node.test, (ast.Name, ast.UnaryOp, ast.Compare, ast.BoolOp)):
                    guarded.update(n.id for n in ast.walk(node.test) if isinstance(n, ast.Name))
            if isinstance(node, ast.Slice):
                for bound in (node.lower, node.upper):
                    match bound:
                        case ast.UnaryOp(op=ast.USub(), operand=ast.Call(
                                func=ast.Name(id='len'), args=[ast.Name(id=name)])):
                            bounds.add(name)
        if bounds - guarded:
            return True
    return False


def _warning(req, draft, kind):
    if not draft.code.strip() or draft.truncated:
        return 'incomplete', FAST
    defects = issues(req, draft, True)
    if defects:
        return defects[0], ''
    if kind in ('function', 'repair', 'unknown') and _negative_zero(req, draft):
        return 'negative_zero_slice', THINK
    if kind == 'fragment':
        return review(req, draft, kind)
    return None


class Cascade:
    """Prefer 4B reasoning for literals and tested functions, 8B elsewhere.

    No calibrated probabilities: risk and gain stay null, as for fixed controls.
    """
    modes = (EXPERT, THINK, FAST, PLAIN, ORIGINAL, 'qwen3-1.7b-think', 'qwen3-1.7b')

    def route(self, req: Request, get, *, allowed=None) -> Decision:
        menu = self.modes if allowed is None else tuple(m for m in self.modes if m in allowed)
        if not menu:
            raise ValueError('No eligible Qwen mode')
        kind = context(req)
        first = THINK if THINK in menu and (req.kind == 'literal' or kind == 'function') else menu[0]
        draft = get(first)
        if len(menu) == 1:
            return Decision(first, '', first, None, None, 'single_model')
        warning = _warning(req, draft, kind)
        if not warning:
            return Decision(first, '', first, None, None, 'no_public_warning')
        reason, preferred = warning
        second = preferred if preferred in menu and preferred != first else next(m for m in menu if m != first)
        other = get(second)
        clean = not _warning(req, other, kind)
        # Never swap a valid answer for a flagged challenger. If the original
        # failed a public check, prefer a complete public pass even with warnings.
        rescue = not draft.valid and other.valid and other.code.strip() and not other.truncated
        return Decision(first, second, second if clean or rescue else first, None, None, reason)
