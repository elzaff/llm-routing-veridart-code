"""Partial evaluation and bounded witness search for public literal requests.

No eval/exec, imports, host callables from the input, or access to grader data.
Unsupported syntax, oversized intermediate values and exhausted searches abstain.
"""
from __future__ import annotations

import ast
from itertools import islice, product
import operator
import re


class _Unsupported(Exception):
    pass


class _Break(Exception):
    pass


class _Return(Exception):
    pass


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
_STRINGS = frozenset('capitalize center count endswith find index isalnum isalpha isascii '
                     'isdigit islower isspace isupper join ljust lower lstrip replace rfind '
                     'rjust rstrip split splitlines startswith strip swapcase title upper'.split())
_BUILTINS = {'len': len, 'list': list, 'range': range, 'max': max, 'min': min}
_INPUT = re.compile(r'Find arguments for which the function below returns (.+?)\. f takes (\d+) argument', re.S)
_OUTPUT = re.compile(r'Predict the exact value returned by f\((.*?)\) for the function below', re.S)


def _bounded(x):
    if type(x) is int and abs(x) <= 4096 or x is None or type(x) is bool:
        return x
    if type(x) is str and len(x) <= 256 or type(x) is range and len(x) <= 128:
        return x
    if type(x) is list and len(x) <= 128:
        for value in x:
            if type(value) is list:
                raise _Unsupported
            _bounded(value)
        return x
    raise _Unsupported


def _combine(op, left, right):
    if type(op) not in _BINARY or isinstance(op, ast.Mod) and type(left) is not int:
        raise _Unsupported
    return _bounded(_BINARY[type(op)](left, right))


class _Reducer:
    def __init__(self, env):
        self.env = env
        self.remaining = 1500

    def tick(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise _Unsupported

    def expr(self, n):
        self.tick()
        if isinstance(n, ast.Name):
            return self.env[n.id]
        if isinstance(n, ast.Constant):
            return _bounded(n.value)
        if isinstance(n, ast.List):
            return _bounded([self.expr(x) for x in n.elts])
        if isinstance(n, ast.Subscript):
            s = n.slice
            index = (slice(*(self.expr(v) if v else None for v in (s.lower, s.upper, s.step)))
                     if isinstance(s, ast.Slice) else self.expr(s))
            return _bounded(self.expr(n.value)[index])
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return _bounded(-self.expr(n.operand))
        if isinstance(n, ast.BinOp):
            return _combine(n.op, self.expr(n.left), self.expr(n.right))
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            return _COMPARE[type(n.ops[0])](self.expr(n.left), self.expr(n.comparators[0]))
        if isinstance(n, ast.BoolOp):
            for part in n.values:
                value = self.expr(part)
                if bool(value) == isinstance(n.op, ast.Or):
                    return value
            return value
        if isinstance(n, ast.Call) and not n.keywords:
            args = [self.expr(x) for x in n.args]
            if isinstance(n.func, ast.Name) and n.func.id not in self.env:
                return _bounded(_BUILTINS[n.func.id](*args))
            if isinstance(n.func, ast.Attribute):
                obj, name = self.expr(n.func.value), n.func.attr
                if type(obj) is str and name in _STRINGS:
                    return _bounded(getattr(str, name)(obj, *args))
        raise _Unsupported

    def block(self, body):
        for n in body:
            self.tick()
            if isinstance(n, ast.Return):
                raise _Return(self.expr(n.value))
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                self.env[n.targets[0].id] = self.expr(n.value)
            elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                old = self.env[n.target.id]
                if type(old) is list:
                    raise _Unsupported
                self.env[n.target.id] = _combine(n.op, old, self.expr(n.value))
            elif isinstance(n, ast.If):
                self.block(n.body if self.expr(n.test) else n.orelse)
            elif isinstance(n, ast.Break):
                raise _Break
            elif isinstance(n, (ast.For, ast.While)) and not n.orelse:
                try:
                    if isinstance(n, ast.While):
                        while self.expr(n.test):
                            self.block(n.body)
                    elif isinstance(n.target, ast.Name):
                        for item in self.expr(n.iter):
                            self.env[n.target.id] = item
                            self.block(n.body)
                    else:
                        raise _Unsupported
                except _Break:
                    pass
            elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
                call = n.value
                if not isinstance(call.func, ast.Attribute) or call.keywords:
                    raise _Unsupported
                obj, name = self.expr(call.func.value), call.func.attr
                if type(obj) is not list or name not in ('append', 'insert', 'reverse', 'sort', 'extend'):
                    raise _Unsupported
                args = [self.expr(a) for a in call.args]
                if name != 'extend' and any(type(a) is list for a in args):
                    raise _Unsupported
                getattr(list, name)(obj, *args)
                _bounded(obj)
            else:
                raise _Unsupported


def _reduce(fn, args):
    env = {arg.arg: _bounded(value) for arg, value in zip(fn.args.args, args, strict=True)}
    try:
        _Reducer(env).block(fn.body)
    except _Return as result:
        return result.args[0]
    raise _Unsupported


def _witnesses(goal, arity, fn):
    # Invert common string delimiters, then enumerate short boundary examples.
    if arity == 1:
        yield (goal,)
        separators = dict.fromkeys(n.value for n in ast.walk(fn)
                                   if isinstance(n, ast.Constant) and type(n.value) is str and n.value)
        for sep in islice(separators, 8):
            stripped = goal.replace(sep, '')
            for k in range(min(8, len(stripped)) + 1):
                yield (stripped[k:],)
                yield (stripped[:len(stripped) - k],)
    atoms = (goal, '', 'a', 'b', 'aa', 'ab', 'ba', '0', ' ', goal.lower(), goal[::-1])
    yield from product(dict.fromkeys(atoms), repeat=arity)


def solve_literal(prompt: str) -> str | None:
    """Return a literal assignment, never Python source supplied as an answer."""
    if len(prompt) > 4096:
        return None
    header, fence, listing = prompt.partition('```python\n')
    inverse, forward = _INPUT.match(header), _OUTPUT.match(header)
    if not fence or not (inverse or forward) or not listing.rstrip().endswith('```'):
        return None
    try:
        tree = ast.parse(listing.rstrip()[:-3])
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            return None
        fn = tree.body[0]
        if (fn.name != 'f' or fn.decorator_list or fn.args.defaults or fn.args.posonlyargs
                or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg or fn.returns
                or any(a.annotation for a in fn.args.args) or sum(1 for _ in ast.walk(fn)) > 180):
            return None
        if forward:
            args = ast.literal_eval('(' + forward[1] + ',)')
            result = _reduce(fn, args)
            if type(result) in (str, int, bool, list) and ast.literal_eval(repr(result)) == result:
                return f'ANSWER = {result!r}'
        elif inverse:
            arity, goal = int(inverse[2]), ast.literal_eval(inverse[1])
            if arity not in (1, 2) or type(goal) is not str or len(goal) > 128:
                return None
            for args in islice(_witnesses(goal, arity, fn), 128):
                try:
                    if _reduce(fn, args) == goal:
                        return f'ARGS = {args[0] if arity == 1 else args!r}'
                except (IndexError, ValueError, TypeError, ZeroDivisionError):
                    continue
    except (_Unsupported, _Break, KeyError, SyntaxError, RecursionError, ValueError,
            TypeError, IndexError, OverflowError, ZeroDivisionError):
        return None
    return None
