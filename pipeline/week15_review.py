"""Optional second opinions on Python drafts. Rules flag risks, not proven failures.

No imports of candidate libraries, evaluation of user code, or synthesis of answers.
"""
from __future__ import annotations

import ast
import re
import textwrap

from .week12_policy import Draft, Request, PLAIN, THINK

_COLLECTION = re.compile(r'\b(?:lists?|tuples?|sets?|dicts?|dictionar(?:y|ies)|arrays?|collections?)\b', re.I)
_COORDINATES = re.compile(r'\b(?:unravel\w*|coordinates?|multi[- ]?dimensional indices)\b', re.I)
_EQUAL = re.compile(r'\b(?:equal|fixed|same|uniform)\b', re.I)
_OPTIMUM = re.compile(r'\b(?:parameters?|coefficients?|minimi[sz]er|solution vector|list of values)\b', re.I)
_HIDE = re.compile(r'\b(?:hide|remove|disable|invisible|turn off)\b', re.I)
_OPTIMIZERS = frozenset({'minimize', 'least_squares', 'root', 'linprog', 'differential_evolution'})


def _attr(node):
    return node.func.attr if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) else ''


def _zero(node):
    return isinstance(node, ast.Constant) and node.value == 0


def _reindexes_argument(call):
    # frame.apply passes a Series, not the column name. Looking the Series up
    # again as a key on the same frame can select unrelated columns or fail.
    if not call.args or not isinstance(call.args[0], ast.Lambda):
        return False
    fn = call.args[0]
    frame = call.func.value
    if not isinstance(frame, ast.Name) or not fn.args.args:
        return False
    return any(isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == frame.id
               and isinstance(n.slice, ast.Name) and n.slice.id == fn.args.args[0].arg
               for n in ast.walk(fn.body))


def _fragment(prompt, tree):
    """Prefer a reasoning challenger on arithmetic or call-signature hazards.

    For representation choices, prefer an independent direct interpretation.
    Neither kind of warning is used to grade a model answer.
    """
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    names = {_attr(n) for n in calls}
    if names & {'flatten', 'ravel', 'argsort', 'argmin', 'argmax'} and _COORDINATES.search(prompt):
        if not names & {'unravel_index', 'where', 'nonzero', 'argwhere', 'indices'}:
            return 'flat_coordinates', PLAIN
    if names & _OPTIMIZERS and _OPTIMUM.search(prompt):
        # Only the final statement is a result; intermediate records are normal.
        last = tree.body[-1]
        if isinstance(last, (ast.Assign, ast.AnnAssign, ast.Expr)) and _attr(last.value) in _OPTIMIZERS:
            return 'optimizer_record', PLAIN
    for call in calls:
        method = _attr(call)
        if method == 'tick_params' and _HIDE.search(prompt):
            # A zero-size artist can still report visible to callers.
            if any(k.arg in ('size', 'length', 'width') and _zero(k.value) for k in call.keywords):
                return 'size_not_visibility', PLAIN
        if method == 'transform' and 'groupby' in names and call.args:
            if isinstance(call.args[0], ast.Constant) and call.args[0].value in ('min', 'max'):
                if any(isinstance(n, ast.Eq) for n in ast.walk(tree)) and not re.search(r'\b(?:ties|tied)\b', prompt, re.I):
                    return 'group_extrema_ties', PLAIN
        if method == 'apply' and _reindexes_argument(call):
            return 'series_as_key', THINK
        if method == 'array_split' and _EQUAL.search(prompt) and len(call.args) > 1:
            # Unequal last chunk if the original length is not divisible.
            if isinstance(call.args[1], ast.BinOp) and isinstance(call.args[1].op, ast.FloorDiv):
                if not any(isinstance(n, ast.Mult) for n in ast.walk(call.args[0])):
                    return 'uneven_sections', THINK
        if method == 'one_hot' and len(call.args) > 2:
            # TensorFlow's third positional argument is on_value, not dtype.
            value = call.args[2]
            if isinstance(value, ast.Attribute) and re.fullmatch(r'(?:u?int|float|bfloat)\d+|bool', value.attr):
                return 'dtype_as_value', THINK
    if names & {'sqrt', 'norm', 'std'} and not names & {'clip', 'maximum', 'where', 'nan_to_num'}:
        if any(isinstance(n, (ast.If, ast.IfExp, ast.Try, ast.Assert)) for n in ast.walk(tree)):
            return None
        if any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and _attr(n.right) in ('sqrt', 'norm', 'std')
               for n in ast.walk(tree)):
            return 'unguarded_normalization', THINK
    return None


def review(req: Request, draft: Draft, kind: str):
    if kind == 'function' and not draft.valid and draft.compile_ok and not draft.truncated:
        if _COLLECTION.search(req.prompt):
            return 'collection_disagreement', 'qwen3-1.7b'
    if kind != 'fragment' or not draft.valid or len(draft.code) > 16384:
        return None
    try:
        tree = ast.parse(textwrap.dedent(draft.code))
    except (SyntaxError, RecursionError, ValueError):
        return None
    return _fragment(req.prompt, tree)
