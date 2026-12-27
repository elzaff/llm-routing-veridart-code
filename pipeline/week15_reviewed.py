"""Opt-in, post-study review of single-call Economy accepts. No learned thresholds."""
from __future__ import annotations

import ast
import re
from textwrap import dedent

from .week12_policy import EXPERT, FAST, Request
from .week15_cascade import _warning
from .week15_economy import Economy, _confirmed
from .week15_examples import _examples
from .week15_policy import Decision, context


# These are reasons to seek an independent answer, not assertions of incorrectness.
def _contract_risk(prompt: str, code: str) -> str:
    if len(code) > 16384 or len(prompt) > 16384:
        return 'review_limit'
    try:
        tree = ast.parse(dedent(code))
    except (SyntaxError, RecursionError, ValueError):
        return 'unparsed'
    specification = prompt.partition('```')[0].casefold()
    calls = set()
    modulo = False
    padded = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Mod):
            modulo = True
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                calls.add(node.func.attr)
            elif isinstance(node.func, ast.Name):
                calls.add(node.func.id)
                if node.func.id == 'range' and len(node.args) == 1:
                    match node.args[0]:
                        case ast.BinOp(ast.Name(id=key), ast.Add(), ast.Constant(value=1)):
                            padded.add(key)
    if re.search(r'\bsort(?:ed|ing)?\b', specification) and not calls.intersection({'sort','sorted','heappop'}):
        return 'ordering_not_explicit'
    if re.search(r'\b(?:no|without|remove|exclude|ignore) duplicates?\b', specification):
        return 'uniqueness_obligation'
    if 'round' in calls and re.search(r'\b(?:half|halves|ties|away from zero)\b', specification):
        return 'rounding_convention'
    if re.search(r'\b(?:cycle|cycles|cyclic)\b', specification):
        return 'cycle_or_missing_link'
    if re.search(r'\b(?:modulo|congruent)\b', specification):
        if not modulo or re.search(r'\b(?:negative|signed|congruent)\b', specification):
            return 'residue_domain'
    if len(padded) >= 2 and ('<=' in specification or 'half-open' in specification):
        return 'padded_bounds'
    return ''


class Reviewed(Economy):
    def route(self, req: Request, get, *, allowed=None) -> Decision:
        if allowed is not None and not {FAST, EXPERT}.issubset(allowed):
            return super().route(req, get, allowed=allowed)
        cheap = None

        def purchase(mode):
            nonlocal cheap
            draft = get(mode)
            if mode == FAST:
                cheap = draft
            return draft

        decision = super().route(req, purchase, allowed=allowed)
        if decision.first != FAST or decision.second or decision.reason != 'accept_first':
            return decision
        reason = _contract_risk(req.prompt, cheap.code)
        if not reason:
            return decision
        expert = get(EXPERT)
        checked = req if req.has_tests else Request.parse(req.prompt, True)
        accept = not _warning(checked, expert, context(checked))
        if accept and not req.has_tests:
            accept = _confirmed(_examples(req.prompt), expert.code)
        return Decision(FAST, EXPERT, EXPERT if accept else FAST, None, None, reason)
