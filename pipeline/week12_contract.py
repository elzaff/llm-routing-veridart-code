"""Post-pilot routing rules. No IDs, model scores or private tests at inference."""
from __future__ import annotations

import ast
import re
from typing import Callable

from .week12_literal import solve_literal
from .week12_policy import Draft, EXPERT, ORIGINAL, PLAIN, Request, initial

_FIX = re.compile(r'\b(has a bug|buggy|fix the bug|corrected function)\b', re.I)
_TARGET = re.compile(r'(?m)^\s*(\w+)\s*=.*#\s*put solution in this variable')


def _writes(code: str, target: str) -> bool:
    """Allow assignments, unpacking, subscript writes and in-place operations."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if not any(k.arg == 'inplace' and isinstance(k.value, ast.Constant) and k.value.value is True
                       for k in node.keywords):
                continue
            node = node.func.value
        elif not isinstance(getattr(node, 'ctx', None), ast.Store):
            continue
        while isinstance(node, (ast.Attribute, ast.Subscript)):
            node = node.value
        if isinstance(node, ast.Name) and node.id == target:
            return True
    return False


def route_models(req: Request, get: Callable[[str], Draft], *, repair=True, binding=True) -> str:
    """Return a purchased model. Use original 4B for testable repairs, not generation."""
    first = initial(req, EXPERT)
    if repair and req.kind == 'function' and _FIX.search(req.prompt):
        first = ORIGINAL
    draft = get(first)
    if first != EXPERT and not draft.valid:
        get(EXPERT)
        return EXPERT
    if binding and req.kind == 'fragment' and (match := _TARGET.search(req.prompt)):
        target = match[1]
        if not draft.valid or not _writes(draft.code, target):
            other = get(PLAIN)
            if other.valid and _writes(other.code, target):
                return PLAIN
    return first


def route_hybrid(req: Request, get: Callable[[str], Draft]) -> str:
    """Either a synthesized assignment or a model key. One tool attempt, at most two LLM calls."""
    if req.kind == 'literal' and (answer := solve_literal(req.prompt)) is not None:
        return answer
    return route_models(req, get)
