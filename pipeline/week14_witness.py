"""Repair literal arguments against a public target, never a hidden output.

Only inverse requests are eligible. No forward prediction is executed here.
All calls to the supplied function take place inside the bounded Monty interpreter.
"""
from __future__ import annotations

import ast
from itertools import islice, product
from time import perf_counter

from pydantic_monty import MontyRuntimeError, MontySyntaxError

from .week12_hybrid import LIMITS
from .week12_literal import _INPUT

MAX_PROBES = 96


def _contract(prompt):
    header, fence, code = prompt.partition('```python\n')
    match = _INPUT.match(header)
    if (len(prompt) > 4096 or not fence or not match or 'do not call' in header.lower()
            or not code.rstrip().endswith('```')):
        return None
    arity = int(match[2])
    tree = ast.parse(code.rstrip()[:-3])
    if not 1 <= arity <= 3 or len(tree.body) != 1:
        return None
    fn = tree.body[0]
    if (not isinstance(fn, ast.FunctionDef) or fn.name != 'f' or fn.decorator_list
            or len(fn.args.args) != arity or fn.args.defaults or fn.args.kwonlyargs
            or fn.args.posonlyargs or fn.args.vararg or fn.args.kwarg or fn.returns
            or any(a.annotation for a in fn.args.args)):
        return None
    nodes = list(ast.walk(fn))
    if len(nodes) > 200 or any(isinstance(n, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal))
                               or isinstance(n, ast.Attribute) and n.attr.startswith('_') for n in nodes):
        return None
    goal = ast.literal_eval(match[1])
    return fn, goal, arity


def _variations(value):
    yield value
    if isinstance(value, (str, list, tuple, bytes)) and len(value) <= 128:
        yield value[::-1]
        yield value[1:]
        yield value[:-1]
        yield value + value[:1]
        yield len(value)
        if isinstance(value, str):
            yield value.lower()
            yield value.upper()
            yield value.strip()
            yield value.split()
            yield list(value)
        elif isinstance(value, (tuple, list)) and all(isinstance(x, str) for x in value):
            for sep in ('', ' ', ',', '-'):
                yield sep.join(value)
    elif type(value) is int and abs(value) < 100000:
        yield value + 1
        yield value - 1
        yield -value
    elif isinstance(value, dict) and len(value) <= 64:
        yield list(value)
        yield list(value.values())
        yield list(value.items())
        if all(isinstance(k, str) and type(v) is int and 0 <= v <= 64 for k, v in value.items()):
            yield ''.join(k * v for k, v in value.items())


def _seeds(code, arity):
    if len(code) > 4096:
        return ()
    try:
        tree = ast.parse(code)
        for stmt in tree.body:
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == 'ARGS'):
                value = ast.literal_eval(stmt.value)
                if arity == 1:
                    return (value,)
                if isinstance(value, tuple) and len(value) == arity:
                    return value
    except (ValueError, SyntaxError, RecursionError, TypeError):
        return ()
    return ()


def _arguments(fn, target, arity, seed):
    if seed:
        yield seed
        for i, original in enumerate(seed):
            for value in _variations(original):
                yield (*seed[:i], value, *seed[i+1:])
    atoms = [target, '', 0, 1, -1, 'a', ' ', [], {}, [target]]
    atoms.extend(n.value for n in ast.walk(fn) if isinstance(n, ast.Constant)
                 and type(n.value) in (str, int) and len(repr(n.value)) <= 32)
    atoms.extend(_variations(target))
    for atom in atoms:
        if seed:
            for i in range(arity):
                yield (*seed[:i], atom, *seed[i+1:])
        yield (atom,) * arity
    if arity > 1:
        yield from product(atoms[:12], repeat=arity)


def _unique(fn, target, arity, seed):
    seen = set()
    for args in _arguments(fn, target, arity, seed):
        literal = repr(args)
        if len(literal) <= 1024 and literal not in seen:
            seen.add(literal)
            # Materialize each literal independently: Monty preserves aliases between
            # inputs. A mutating function must not alter the target or another probe.
            try:
                yield ast.literal_eval(literal)
            except (SyntaxError, ValueError, RecursionError):
                continue


def recover(pool, prompt, draft):
    """Return first confirmed witness and number of submitted probes; abstain on limits."""
    try:
        spec = _contract(prompt)
    except (SyntaxError, ValueError, RecursionError, TypeError, OverflowError):
        return None, 0
    if spec is None:
        return None, 0
    fn, target, arity = spec
    seed = _seeds(draft, arity)
    args = list(islice(_unique(fn, target, arity, seed), MAX_PROBES))
    start = perf_counter()
    program = ast.unparse(fn) + '''
found = -1
for i, candidate in enumerate(probes):
    try:
        if f(*candidate) == expected:
            found = i
            break
    except (TypeError, ValueError, IndexError, KeyError, ZeroDivisionError, AttributeError, OverflowError):
        continue
found'''
    for begin in range(0, len(args), 16):
        if perf_counter() - start > 0.30:
            return None, begin
        chunk = args[begin:begin + 16]
        try:
            with pool.checkout(limits=LIMITS) as session:
                index = session.feed_run(program, inputs={'probes': chunk, 'expected': target})
        except (MontySyntaxError, MontyRuntimeError, ValueError, TypeError, OverflowError):
            return None, begin + len(chunk)
        if type(index) is int and 0 <= index < len(chunk):
            values = chunk[index]
            answer = values if arity > 1 else values[0]
            return f'ARGS = {answer!r}', begin + len(chunk)
    return None, len(args)
