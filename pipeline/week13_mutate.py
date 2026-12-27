"""Bounded syntax-directed repair of public Python buggy functions."""

from __future__ import annotations

import ast
from copy import copy
import re
from textwrap import dedent
from time import perf_counter

from .week13_repair import check_source, score

_MAX_CHARS = 16_384
_MAX_NODES = 600
_MAX_TRIALS = 72
_SEARCH_SECONDS = 0.65
_FENCE = re.compile(r'^ *```(?:python|py)?[ \t]*\r?\n(.*?)^ *```[ \t]*\r?$', re.I | re.M | re.S)


def _changed(node, **fields):
    result = copy(node)
    for field, value in fields.items():
        setattr(result, field, value)
    return result


def _name(name):
    return ast.Name(id=name, ctx=ast.Load())


def _call(name, *args):
    return ast.Call(func=_name(name), args=list(args), keywords=[])


def _public(checks, entries):
    script = '\n'.join(checks)
    body = ast.parse(script).body
    start = next((i for i, n in enumerate(body) if not isinstance(n, (ast.Import, ast.ImportFrom))), len(body))
    harness = body[start:]
    if not harness:
        return None
    if isinstance(harness[0], ast.FunctionDef):
        last = harness[-1]
        if (not isinstance(last, ast.Expr) or not isinstance(last.value, ast.Call)
                or len(last.value.args) != 1 or not isinstance(last.value.args[0], ast.Name)):
            return None
        entry = last.value.args[0].id
        if entry not in entries or entry == 'check':
            return None
        check_source((ast.unparse(ast.Module(body=harness, type_ignores=[])),), entry)
        return entry, script
    if all(isinstance(n, ast.Assert) for n in harness):
        called = {n.func.id for stmt in harness for n in ast.walk(stmt.test)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)} & entries
        if len(called) == 1:
            return next(iter(called)), script
    return None


def _body_nodes(body):
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield node
        yield from _body_nodes(ast.iter_child_nodes(node))


def _boolean(node):
    return (isinstance(node, (ast.Compare, ast.BoolOp))
            or isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
            or isinstance(node, ast.Constant) and type(node.value) is bool
            or isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in {'all', 'any', 'bool', 'isinstance'})


def _predicate_edits(fn, nodes, module_funcs, module_loads):
    loads = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    helpers = []
    for helper in (*module_funcs, *(n for n in fn.body if isinstance(n, ast.FunctionDef))):
        if helper is fn or helper.name in loads:
            continue
        if helper in module_funcs and helper.name in module_loads:
            continue
        args = helper.args
        if len(args.args) + len(args.posonlyargs) != 1 or args.kwonlyargs or args.vararg or args.kwarg:
            continue
        returns = [n.value for n in _body_nodes(helper.body) if isinstance(n, ast.Return)]
        if returns and all(_boolean(value) for value in returns):
            helpers.append((helper.name, 0 if helper in module_funcs else helper.lineno))

    bound = [(stmt.targets[0].id, stmt.lineno) for stmt in fn.body
             if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
             and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id not in loads
             and _boolean(stmt.value)]
    for node in nodes:
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            test = node.test
            for name, line in bound:
                if line < node.lineno:
                    yield 4, test, _name(name)
                    yield 18, test, ast.BoolOp(op=ast.And(), values=[test, _name(name)])
            operands = (test.left, *test.comparators) if isinstance(test, ast.Compare) else (test,)
            for name, line in helpers:
                if line < node.lineno:
                    for operand in operands:
                        if isinstance(operand, (ast.Name, ast.Subscript, ast.Attribute)):
                            # Preserve the original guard (for example a valid range)
                            # before trying an outright replacement.
                            call = _call(name, operand)
                            yield 7, test, ast.BoolOp(op=ast.And(), values=[test, call])
                            yield 8, test, call
        elif isinstance(node, ast.comprehension) and isinstance(node.target, ast.Name):
            for name, line in helpers:
                if line < node.iter.lineno:
                    yield 12, node, _changed(node, ifs=[*node.ifs, _call(name, _name(node.target.id))])
                    if node.ifs:
                        yield 14, node, _changed(node, ifs=[_call(name, _name(node.target.id))])
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id == 'filter' and len(node.args) == 2):
            for name, line in helpers:
                if line < node.lineno:
                    yield 5, node, _changed(node, args=[_name(name), node.args[1]])
        elif isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            for name, line in helpers:
                if line < node.lineno:
                    test = _call(name, _name(node.target.id))
                    yield 20, node, _changed(node, body=[ast.If(test=test, body=node.body, orelse=[])])


def _key_arg():
    return ast.arguments(posonlyargs=[], args=[ast.arg(arg='item')], vararg=None, kwonlyargs=[],
                         kw_defaults=[], kwarg=None, defaults=[])


def _sort_edits(node, parent, unique_hint, tie_hint, descending_tie):
    if not isinstance(node, ast.Call):
        return
    fn = node.func
    in_place = isinstance(fn, ast.Attribute) and fn.attr == 'sort'
    if in_place:
        kind = 'sort'
    elif isinstance(fn, ast.Name) and fn.id in {'sorted', 'min', 'max'} and len(node.args) == 1:
        kind = fn.id
    else:
        return
    if any(kw.arg is None for kw in node.keywords) or any(isinstance(a, ast.Starred) for a in node.args):
        return
    if (kind == 'sorted' and isinstance(parent, ast.Subscript) and parent.value is node
            and isinstance(parent.slice, ast.UnaryOp) and isinstance(parent.slice.op, ast.USub)
            and isinstance(parent.slice.operand, ast.Constant) and parent.slice.operand.value == 1):
        # Selecting the last item sees tied values in the opposite order.
        descending_tie = not descending_tie
    keywords = {kw.arg: kw.value for kw in node.keywords}
    key = keywords.get('key')
    reverse = keywords.get('reverse')
    reversed_order = kind == 'max' or isinstance(reverse, ast.Constant) and reverse.value is True

    def with_key(value):
        return _changed(node, keywords=[*(kw for kw in node.keywords if kw.arg != 'key'),
                                        ast.keyword(arg='key', value=value)])

    if kind in {'sort', 'sorted'}:
        flag = ast.UnaryOp(op=ast.Not(), operand=reverse) if reverse is not None else ast.Constant(value=True)
        yield 30, node, _changed(node, keywords=[*(kw for kw in node.keywords if kw.arg != 'reverse'),
                                                  ast.keyword(arg='reverse', value=flag)])

    if isinstance(key, ast.Lambda):
        args, body = key.args, key.body
        if len(args.args) + len(args.posonlyargs) != 1 or args.vararg or args.kwarg or args.kwonlyargs:
            return
        var = _name((args.posonlyargs or args.args)[0].arg)
    elif isinstance(key, ast.Name):
        args, var = _key_arg(), _name('item')
        body = _call(key.id, var)
    elif key is None:
        args, var, body = _key_arg(), _name('item'), None
    else:
        return

    # When a key was deleted, try cardinality with a stable lexical tie break.
    # Public function skeletons need not retain the original docstring.
    if body is None and not unique_hint:
        for size in (_call('len', var), _call('len', _call('set', var))):
            for item in (size, ast.UnaryOp(op=ast.USub(), operand=size)):
                keys = ast.Tuple(elts=[item, var], ctx=ast.Load())
                # Prefer a stable key over moving the selected index, which can
                # silently break one-element inputs.
                yield 15, node, with_key(ast.Lambda(args=args, body=keys))
    shapes = [(False, body)] if body is not None else []
    plain_size = (isinstance(body, ast.Call) and isinstance(body.func, ast.Name)
                  and body.func.id == 'len' and len(body.args) == 1
                  and isinstance(body.args[0], ast.Name) and body.args[0].id == var.id)
    if plain_size or body is None and unique_hint:
        shapes.append((True, _call('len', _call('set', var))))
    for changed, value in shapes:
        candidate = with_key(ast.Lambda(args=args, body=value)) if changed else node
        if changed:
            yield 12 if unique_hint else 43, node, candidate
        rank = 6 if tie_hint else 32
        if changed and not unique_hint:
            rank += 12
        elif not changed and len(shapes) > 1 and unique_hint:
            rank += 8
        keyed = with_key(ast.Lambda(args=args, body=ast.Tuple(elts=[value, var], ctx=ast.Load())))
        if descending_tie == reversed_order or in_place:
            yield rank, node, keyed
        if not in_place:
            # Stable primary sort (or first equal min/max) preserves secondary order.
            order = [ast.keyword(arg='reverse', value=ast.Constant(value=True))] if descending_tie else []
            ordered = ast.Call(func=_name('sorted'), args=[node.args[0]], keywords=order)
            yield rank + 1, node, _changed(candidate, args=[ordered])
        if descending_tie != reversed_order and not in_place:
            yield rank + 4, node, keyed
        if (reversed_order != descending_tie and (reverse is None or isinstance(reverse, ast.Constant))
                and isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == 'len'):
            # Flip a numeric primary key instead of allocating a secondary sorted copy.
            signed = ast.UnaryOp(op=ast.USub(), operand=value)
            key_value = ast.Lambda(args=args, body=ast.Tuple(elts=[signed, var], ctx=ast.Load()))
            adjusted = with_key(key_value)
            if kind in {'min', 'max'}:
                adjusted = _changed(adjusted, func=_name(_BUILTINS[kind]))
            else:
                adjusted = _changed(adjusted, keywords=[
                    *(kw for kw in adjusted.keywords if kw.arg != 'reverse'),
                    ast.keyword(arg='reverse', value=ast.Constant(value=descending_tie)),
                ])
            yield rank, node, adjusted


_COMPARE = {ast.Lt: (ast.LtE, ast.Gt), ast.LtE: (ast.Lt, ast.GtE),
            ast.Gt: (ast.GtE, ast.Lt), ast.GtE: (ast.Gt, ast.LtE),
            ast.Eq: (ast.NotEq,), ast.NotEq: (ast.Eq,), ast.Is: (ast.IsNot, ast.Eq),
            ast.IsNot: (ast.Is, ast.NotEq), ast.In: (ast.NotIn,), ast.NotIn: (ast.In,)}
_ARITHMETIC = {ast.Add: (ast.Sub, ast.Mult), ast.Sub: (ast.Add,), ast.Mult: (ast.Add, ast.Pow),
               ast.Pow: (ast.Mult,), ast.FloorDiv: (ast.Div, ast.Mod), ast.Div: (ast.FloorDiv,),
               ast.Mod: (ast.FloorDiv,), ast.BitAnd: (ast.BitOr, ast.BitXor),
               ast.BitOr: (ast.BitAnd, ast.BitXor), ast.BitXor: (ast.BitAnd, ast.BitOr)}
_BUILTINS = {'min': 'max', 'max': 'min', 'all': 'any', 'any': 'all'}
_INT_CONTEXTS = (ast.BinOp, ast.AugAssign, ast.Compare, ast.Call, ast.Subscript, ast.Slice, ast.Return)


def _residues(test):
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], (ast.Eq, ast.NotEq)):
        return None
    lhs, rhs = test.left, test.comparators[0]
    if isinstance(lhs, ast.Constant):
        lhs, rhs = rhs, lhs
    if (not isinstance(lhs, ast.BinOp) or not isinstance(lhs.op, ast.Mod)
            or not isinstance(lhs.right, ast.Constant) or type(lhs.right.value) is not int
            or not 1 <= lhs.right.value <= 32 or not isinstance(rhs, ast.Constant)
            or type(rhs.value) is not int):
        return None
    values = set(range(lhs.right.value))
    hits = values & {rhs.value}
    return ast.dump(lhs), values - hits if isinstance(test.ops[0], ast.NotEq) else hits


def _unreachable_edits(node):
    if not isinstance(node, ast.If) or not node.orelse or not isinstance(node.orelse[0], ast.If):
        return
    first = _residues(node.test)
    if not first or not first[1]:
        return
    follow = node.orelse[0].test
    parts = follow.values if isinstance(follow, ast.BoolOp) and isinstance(follow.op, ast.And) else [follow]
    for part in parts:
        second = _residues(part)
        if second and first[0] == second[0] and second[1] <= first[1]:
            flip, = _COMPARE[type(part.ops[0])]
            yield 2, part, _changed(part, ops=[flip()])
        elif (second and first[0] == second[0] and len(parts) == 1 and node.orelse[0].orelse
              and not first[1] & second[1] and isinstance(part.left, ast.BinOp)):
            # Complementary branches with the same modulus make the final else dead.
            # Try adjacent periods using the first branch's equality convention.
            period = part.left.right.value
            for divisor in (period + 1, period - 1):
                if divisor > 1:
                    lhs = _changed(part.left, right=ast.Constant(value=divisor))
                    yield 3, part, _changed(part, left=lhs, ops=node.test.ops)


def _ordinary_edits(node, parent):
    if isinstance(node, ast.Compare):
        for i, op in enumerate(node.ops):
            is_mod = any(isinstance(side, ast.BinOp) and isinstance(side.op, ast.Mod)
                         for side in ((node.left if not i else node.comparators[i - 1]), node.comparators[i]))
            for offset, family in enumerate(_COMPARE.get(type(op), ())):
                rank = 16 if is_mod or isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) else 24
                yield rank + offset * 12, node, _changed(node, ops=[*node.ops[:i], family(), *node.ops[i + 1:]])
    elif isinstance(node, (ast.BinOp, ast.AugAssign)):
        for i, family in enumerate(_ARITHMETIC.get(type(node.op), ())):
            yield 22 + i * 12, node, _changed(node, op=family())
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Sub, ast.Div, ast.FloorDiv, ast.Mod)):
            yield 31, node, _changed(node, left=node.right, right=node.left)
    elif isinstance(parent, _INT_CONTEXTS) and isinstance(node, (ast.Constant, ast.UnaryOp)):
        if isinstance(node, ast.Constant):
            number = node.value
        elif isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and type(node.operand.value) is int:
            number = -node.operand.value
        else:
            return
        if type(number) is int and abs(number) <= 1000:
            rank = 19 if isinstance(parent, (ast.Compare, ast.Subscript, ast.Slice, ast.Call)) else 26
            for offset in (1, -1):
                yield rank, node, ast.Constant(value=number + offset)
    elif isinstance(node, (ast.If, ast.IfExp, ast.While)):
        test = node.test
        negated = test.operand if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) else ast.UnaryOp(op=ast.Not(), operand=test)
        yield 36, test, negated
    elif isinstance(node, ast.BoolOp):
        yield 23, node, _changed(node, op=ast.Or() if isinstance(node.op, ast.And) else ast.And())
        for i in range(len(node.values)):
            kept = node.values[:i] + node.values[i + 1:]
            yield 40, node, kept[0] if len(kept) == 1 else _changed(node, values=kept)
    elif isinstance(node, ast.Tuple) and len(node.elts) == 2 and isinstance(node.ctx, ast.Load):
        yield 21, node, _changed(node, elts=node.elts[::-1])
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        if name in _BUILTINS:
            yield 17, node, _changed(node, func=_name(_BUILTINS[name]))
        if name == 'range' and len(node.args) in (1, 2, 3):
            index = int(len(node.args) > 1)
            stop = node.args[index]
            if not isinstance(stop, (ast.Constant, ast.Starred)):
                for op in (ast.Add(), ast.Sub()):
                    yield 20, stop, ast.BinOp(left=stop, op=op, right=ast.Constant(value=1))
    elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        part = node.slice
        for field in ('lower', 'upper'):
            endpoint = getattr(part, field)
            if endpoint is not None and not isinstance(endpoint, ast.Constant):
                for op in (ast.Add(), ast.Sub()):
                    yield 28, endpoint, ast.BinOp(left=endpoint, op=op, right=ast.Constant(value=1))
        if part.step is None:
            yield 38, part, _changed(part, step=ast.Constant(value=-1))


def _edits(tree, entry, locations):
    main = next(fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name == entry)
    doc = (ast.get_docstring(main) or '').lower()
    unique = bool(re.search(r'\b(?:unique|distinct)\b', doc))
    ties = bool(re.search(r'\b(?:ties?|lexicograph\w*|alphabetic\w*)\b', doc))
    descending = bool(re.search(r'(?:lexicograph\w*|alphabetic\w*)\s+(?:largest|greatest|last|descending)', doc))
    top = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    loads = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    # Prefer edits to the entry point over equally plausible edits to helpers.
    functions = [main, *(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n is not main)]
    for fn in functions:
        nodes = list(_body_nodes(fn.body))
        yield from _predicate_edits(fn, nodes, top, loads)
        for node in nodes:
            parent = locations[node][0]
            yield from _unreachable_edits(node)
            yield from _sort_edits(node, parent, unique, ties, descending)
            yield from _ordinary_edits(node, parent)


def _locations(tree):
    for node in ast.walk(tree):
        for field, value in ast.iter_fields(node):
            if isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, ast.AST):
                        yield item, (node, field, i)
            elif isinstance(value, ast.AST):
                yield value, (node, field, None)


def _variant(tree, location, old, new):
    parent, field, index = location
    if index is None:
        setattr(parent, field, new)
        try:
            return ast.unparse(tree)
        finally:
            setattr(parent, field, old)
    items = getattr(parent, field)
    items[index] = new
    try:
        return ast.unparse(tree)
    finally:
        items[index] = old


def repair(pool, prompt: str, checks: tuple[str, ...]) -> str | None:
    """Return one locally edited function module passing all supplied public checks, or abstain."""
    if not checks or len(prompt) > _MAX_CHARS or sum(map(len, checks)) > _MAX_CHARS:
        return None
    deadline = perf_counter() + _SEARCH_SECONDS
    blocks = _FENCE.findall(prompt) or [prompt]
    for block in blocks:
        try:
            tree = ast.parse(dedent(block))
            if sum(1 for _ in ast.walk(tree)) > _MAX_NODES:
                continue
            entries = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
            contract = _public(checks, entries) if entries else None
        except (SyntaxError, ValueError, RecursionError):
            continue
        if contract:
            break
    else:
        return None

    entry, public = contract
    try:
        original = ast.unparse(tree)
        if perf_counter() >= deadline or score(pool, original, entry, public) == 'pass':
            return None
        locations = dict(_locations(tree))
        seen = {original}
        trials = 0
        for _, old, new in sorted(_edits(tree, entry, locations), key=lambda item: item[0]):
            if trials >= _MAX_TRIALS or perf_counter() >= deadline:
                break
            candidate = _variant(tree, locations[old], old, new)
            if candidate in seen:
                continue
            seen.add(candidate)
            trials += 1
            if score(pool, candidate, entry, public) == 'pass':
                return candidate
    except (ValueError, RecursionError):
        return None
    return None
