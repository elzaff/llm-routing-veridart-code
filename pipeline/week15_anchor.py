"""Expert by default. Route forward traces to a specialist, verify inverse answers."""
from __future__ import annotations

from .week12_policy import EXPERT, FAST, PLAIN, THINK, Request
from .week15_cascade import Cascade, _warning
from .week15_policy import Decision, context


class Anchor(Cascade):
    """Choose only observed completions. Neither tests nor prices are required."""

    def route(self, req: Request, get, *, allowed=None) -> Decision:
        menu = tuple(m for m in self.modes if allowed is None or m in allowed)
        if not menu:
            raise ValueError('No eligible Qwen mode')
        kind = context(req)
        # A public example passing does not license a blanket function downgrade.
        # Forward predictions cannot call the supplied function. For inverse tasks
        # start with the expert and challenge only an observed contradiction.
        first = THINK if kind == 'forward' and THINK in menu else menu[0]
        draft = get(first)
        if len(menu) == 1:
            return Decision(first, '', first, None, None, 'single_model')
        warning = _warning(req, draft, kind)
        if not warning:
            return Decision(first, '', first, None, None, 'no_public_warning')
        reason, preferred = warning
        if kind in ('forward', 'inverse'):
            # Direct models frequently ignore the required literal envelope.
            preferred = EXPERT if first != EXPERT else THINK
        elif not preferred:
            preferred = PLAIN if kind == 'fragment' else FAST
        second = next(m for m in (preferred, *menu) if m != first and m in menu)
        other = get(second)
        # A second warning is not an improvement, even on a public failure.
        winner = first if _warning(req, other, kind) else second
        return Decision(first, second, winner, None, None, reason)
