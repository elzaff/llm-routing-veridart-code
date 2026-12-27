"""Negative routing evidence from public prompt and purchased draft only."""
from __future__ import annotations

import ast
from functools import lru_cache
from io import StringIO
from itertools import islice
import math
import re
import symtable
import textwrap
import tokenize
from typing import TYPE_CHECKING

from .week13_verify import _TARGET, _monty_pool

if TYPE_CHECKING:
    from .week12_policy import Draft, Request


_MAX_SOURCE = 16_384
_NO_LITERAL = object()
_FENCE = re.compile(r'^```(?:python|py)?[ \t]*\r?\n(.*?)^```[ \t]*\r?$', re.M | re.S | re.I)
_INVERSE = re.compile(
    r'^Find arguments for which the function below returns (.+)\.\s+f takes (\d{1,2}) arguments?\b', re.M | re.S
)
_FORWARD = re.compile(r'^Predict the exact value returned by f\(', re.M)
_NO_CALL = re.compile(r'\b(?:do not|never|without)\b[^.\n;]*\b(?:call(?:ing)?|execut(?:e|ing)|run(?:ning)?)\b', re.I)
_ASSIGNMENT = re.compile(r'\b(ARGS|ANSWER)\s*=\s*<value>')
_DEF = re.compile(r'^(?:async[ \t]+)?def[ \t]+\w+[ \t]*\(', re.M)
_BODY = 'Write only the body of the function shown above (indented, ending with its return)'
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_NUMERIC = frozenset({bool, int, float, complex})  # Public literal checks use Python equality.


def _parse(source):
    try:
        return ast.parse(textwrap.dedent(source))
    except (SyntaxError, ValueError, RecursionError):
        return None


def _literal(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, RecursionError):
        return _NO_LITERAL


def _scoped(body):
    """Walk one scope, excluding nested function and class bodies."""
    pending = list(body)
    while pending:
        node = pending.pop()
        if not isinstance(node, _SCOPES):
            yield node
            pending.extend(ast.iter_child_nodes(node))


def _portable(value, depth=0):
    # Monty conversion may produce nonliteral values. Compare only plain builtins,
    # never Python objects with user-defined equality, and bound comparison depth.
    kind = type(value)
    if kind is float:
        return math.isfinite(value)
    if kind is complex:
        return math.isfinite(value.real) and math.isfinite(value.imag)
    if kind in (bool, int, str, bytes, type(None)):
        return True
    if depth >= 16 or kind not in (dict, list, set, tuple) or len(value) > 512:
        return False
    return all(_portable(item, depth + 1) for item in (value.items() if kind is dict else value))


def _inverse(fn, arity, goal, tree):
    # Exactly one proposed literal. One argument is passed as-is, even if its
    # value is a tuple. Only the explicit multi-argument envelope is unpacked.
    match tree.body:
        case [ast.Assign(targets=[ast.Name(id='ARGS')], value=node)]:
            value = _literal(node)
        case _:
            return ()
    if value is _NO_LITERAL:
        return ()
    if arity != 1 and (type(value) is not tuple or len(value) != arity):
        return ('inverse_arity_mismatch',)
    args = (value,) if arity == 1 else value
    params = fn.args
    if (len(params.posonlyargs) + len(params.args) != arity or params.kwonlyargs
            or params.defaults or params.vararg or params.kwarg or fn.returns
            or any(arg.annotation for arg in (*params.posonlyargs, *params.args))
            or not _portable(args) or not _portable(goal)):
        return ()
    nodes = list(islice(ast.walk(fn), 513))
    if len(nodes) == 513 or any(
        isinstance(n, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal))
        or isinstance(n, ast.Attribute) and n.attr.startswith('_')
        or isinstance(n, ast.Name) and n.id.startswith('_week15_')
        for n in nodes
    ):
        return ()
    try:
        from pydantic_monty import MontyError
    except ImportError:
        return ()
    try:
        pool = _monty_pool()
        if pool is None:
            return ()
        # No draft source, OS policy, external modules, or host callbacks.
        source = ast.unparse(fn) + '''
try:
    _week15_result = (False, f(*_week15_arguments))
except (IndexError, ZeroDivisionError):
    _week15_result = (True, None)
_week15_result'''
        with pool.checkout(limits={'max_memory': 2_000_000, 'max_recursion_depth': 40,
                                   'max_feed_duration_secs': 0.10}) as session:
            failed, actual = session.feed_run(source, inputs={'_week15_arguments': args})
    except (MontyError, OSError, TimeoutError, ImportError, ValueError, TypeError, OverflowError, RecursionError):
        return ()
    if failed:
        return ('inverse_domain_error',)
    return ('inverse_output_mismatch',) if _portable(actual) and actual != goal else ()


def _return_kind(node):
    if node is None:
        return type(None)
    if isinstance(node, ast.Constant):
        return type(node.value)
    if isinstance(node, (ast.UnaryOp, ast.BinOp)):
        value = _literal(node)  # Signed literals and Python's complex literal syntax only.
        return None if value is _NO_LITERAL else type(value)
    for syntax, kind in (((ast.List, ast.ListComp), list), ((ast.Dict, ast.DictComp), dict),
                         ((ast.Set, ast.SetComp), set), ((ast.Tuple,), tuple), ((ast.JoinedStr,), str)):
        if isinstance(node, syntax):
            return kind
    return None


def _visible_length(node):
    if isinstance(node, (ast.List, ast.Tuple)) and not any(isinstance(n, ast.Starred) for n in node.elts):
        return len(node.elts)
    if isinstance(node, ast.Constant) and type(node.value) in (str, bytes):
        return len(node.value)
    return None


def _forward(fn, tree):
    answers = [stmt.value for stmt in tree.body if isinstance(stmt, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == 'ANSWER' for t in stmt.targets)]
    if len(answers) > 1:
        return ()
    value = _literal(answers[0]) if answers else _NO_LITERAL
    if value is _NO_LITERAL:
        return ('forward_nonliteral_answer',)
    if fn is None or any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(fn)):
        return ()
    kinds, lengths = set(), set()
    for node in _scoped(fn.body):
        if isinstance(node, ast.Return):
            kind = _return_kind(node.value)
            if kind is None:
                return ()
            kinds.add(kind)
            lengths.add(_visible_length(node.value))
    if not isinstance(fn.body[-1], ast.Return):
        kinds.add(type(None))  # Conservatively include a fallthrough path.
    actual = type(value)
    if actual not in kinds and not (actual in _NUMERIC and kinds & _NUMERIC):
        return ('forward_type_mismatch',)
    if actual in (list, tuple, str, bytes) and None not in lengths and len(value) not in lengths:
        return ('forward_length_mismatch',)
    return ()


def _reasoning(prompt, tree):
    fence = _FENCE.search(prompt)
    header = prompt[:fence.start()] if fence else prompt
    template = _ASSIGNMENT.findall(header)
    forward = _FORWARD.search(header) is not None
    inverse = None if forward else _INVERSE.search(header)
    if not (forward and template == ['ANSWER'] or inverse and template == ['ARGS']):
        return ()
    public = _parse(fence[1]) if fence else None
    fn = None
    if public is not None and len(public.body) == 1:
        stmt = public.body[0]
        if isinstance(stmt, ast.FunctionDef) and stmt.name == 'f' and not stmt.decorator_list:
            fn = stmt
    if forward:
        return _forward(fn, tree)
    if fn is None or _NO_CALL.search(header[:inverse.start(1)]) or _NO_CALL.search(header[inverse.end(1):]):
        return ()
    goal_tree = _parse(inverse[1])
    if goal_tree is None or len(goal_tree.body) != 1 or not isinstance(goal_tree.body[0], ast.Expr):
        return ()
    goal = _literal(goal_tree.body[0].value)
    if goal is _NO_LITERAL:
        return ()
    return _inverse(fn, int(inverse[2]), goal, tree)


def _header(source):
    depth = 0
    try:
        for token in tokenize.generate_tokens(StringIO(source).readline):
            if token.exact_type in (tokenize.LPAR, tokenize.LSQB, tokenize.LBRACE):
                depth += 1
            elif token.exact_type in (tokenize.RPAR, tokenize.RSQB, tokenize.RBRACE):
                depth -= 1
            elif token.exact_type == tokenize.COLON and depth == 0:
                row, col = token.end
                lines = source.splitlines(keepends=True)
                tree = _parse(''.join(lines[:row - 1]) + lines[row - 1][:col] + '\n    pass')
                return tree.body[0] if tree else None
            elif token.type == tokenize.NEWLINE:
                return None
    except (tokenize.TokenError, IndentationError):
        return None
    return None


def _accepts_call(params, count, keywords):
    positional_only = len(params.posonlyargs)
    positional = positional_only + len(params.args)
    required = positional - len(params.defaults)
    if count < min(required, positional_only) or count > positional and params.vararg is None:
        return False
    filled = max(0, count - positional_only)
    if not keywords.isdisjoint(arg.arg for arg in params.args[:filled]):
        return False
    if any(arg.arg not in keywords for arg in params.args[filled:max(0, required - positional_only)]):
        return False
    if any(default is None and arg.arg not in keywords for arg, default in zip(params.kwonlyargs, params.kw_defaults)):
        return False
    # Names of positional-only parameters remain valid keys in **kwargs.
    return params.kwarg is not None or keywords <= {arg.arg for arg in (*params.args, *params.kwonlyargs)}


def _function_interface(prompt, code, tree):
    declarations = list(islice(_DEF.finditer(prompt), 2))
    if len(declarations) != 1:
        return ()
    expected = _header(prompt[declarations[0].start():])
    if expected is None:
        return ()
    candidates = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and n.name == expected.name]
    try:
        symbols = symtable.symtable(textwrap.dedent(code), '<draft>', 'exec')
    except (SyntaxError, ValueError, RecursionError):
        return ()
    names = symbols.get_identifiers()
    if any(
        isinstance(n, ast.Name) and n.id in {'exec', 'eval', 'globals', 'locals', 'vars', 'setattr'}
        or isinstance(n, ast.ImportFrom) and n.names[0].name == '*'
        or isinstance(n, ast.Global) and expected.name in n.names
        for n in ast.walk(tree)
    ):
        return ()
    if expected.name not in names:
        return ('function_missing_entrypoint',)
    entry = symbols.lookup(expected.name)
    if not (entry.is_assigned() or entry.is_imported() or entry.is_namespace()):
        return ('function_missing_entrypoint',)
    if len(candidates) != 1 or candidates[0].decorator_list or entry.is_imported():
        return ()
    candidate = candidates[0]
    if any((isinstance(n, ast.Name) and n.id == expected.name and not isinstance(n.ctx, ast.Load))
           or isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name == expected.name
           or isinstance(n, ast.MatchMapping) and n.rest == expected.name
           or isinstance(n, ast.ExceptHandler) and n.name == expected.name
           for n in _scoped(tree.body)) or len(entry.get_namespaces()) != 1:
        return ()
    pos = len(expected.args.posonlyargs) + len(expected.args.args)
    required = {arg.arg for arg, default in zip(expected.args.kwonlyargs, expected.args.kw_defaults) if default is None}
    all_keywords = {arg.arg for arg in expected.args.kwonlyargs}
    if not (_accepts_call(candidate.args, pos - len(expected.args.defaults), required)
            and _accepts_call(candidate.args, pos, all_keywords)):
        return ('function_signature_mismatch',)
    return ()


def _fragment(prompt, tree):
    if _BODY in prompt:
        if not any(isinstance(n, ast.Return) for n in _scoped(tree.body)):
            return ('fragment_missing_return',)
        return ()
    marker = _TARGET.search(prompt)
    if marker is None or not marker[1].isidentifier() or not tree.body:
        return ()
    target = marker[1]
    prose = _FENCE.sub('', prompt[:marker.start()])
    named = rf'(?:`?{re.escape(target)}`?|(?:the[ \t]+)?output)'
    lengths = {int(length) for length in re.findall(
        rf'^[ \t]*(?:The[ \t]+)?(?:{named}[ \t]+length|length of[ \t]+{named})'
        r'[ \t]+must be[ \t]+(?:exactly[ \t]+)?(\d{1,9})\.?[ \t]*$', prose, re.I | re.M
    )}
    if len(lengths) != 1:
        return ()
    match tree.body[-1]:
        case ast.Assign(targets=[ast.Name(id=name)], value=node) if name == target:
            pass
        case _:
            return ()
    length = _visible_length(node)
    if length is None and isinstance(node, (ast.Set, ast.Dict)):
        value = _literal(node)
        if type(value) not in (set, dict):
            return ()
        length = len(value)
    return ('fragment_length_mismatch',) if length is not None and length not in lengths else ()


@lru_cache(maxsize=4096)
def _inspect(prompt, kind, code):
    tree = _parse(code)
    if tree is None:
        return ()
    if kind == 'literal' or _ASSIGNMENT.search(prompt):
        return _reasoning(prompt, tree)
    if kind == 'fragment' or kind == 'unknown' and (_BODY in prompt or _TARGET.search(prompt)):
        return _fragment(prompt, tree)
    if kind == 'function' or kind == 'unknown' and re.search(r'\b(?:function below|function signature)\b', prompt, re.I):
        return _function_interface(prompt, code, tree)
    return ()


def flags(req: Request, draft: Draft) -> tuple[str, ...]:
    """Report only observed contradictions; absence of evidence is not a pass."""
    if not draft.compile_ok or draft.truncated or max(len(req.prompt), len(draft.code)) > _MAX_SOURCE:
        return ()
    return _inspect(req.prompt, req.kind, draft.code)
