"""Ablation: no speculative specialist substitution, including forward traces."""
from __future__ import annotations

from .week12_policy import EXPERT, THINK, Request
from .week15_anchor import Anchor
from .week15_cascade import _warning
from .week15_policy import Decision, context


class Guarded(Anchor):
    def route(self, req: Request, get, *, allowed=None) -> Decision:
        if context(req) != 'forward' or (allowed is not None and not {EXPERT, THINK}.issubset(allowed)):
            return super().route(req, get, allowed=allowed)
        warning = _warning(req, get(EXPERT), 'forward')
        if not warning:
            return Decision(EXPERT, '', EXPERT, None, None, 'no_public_warning')
        other = get(THINK)
        winner = EXPERT if _warning(req, other, 'forward') else THINK
        return Decision(EXPERT, THINK, winner, None, None, warning[0])
