"""Use only literal examples printed in the user's function request."""
from __future__ import annotations

import ast
from functools import lru_cache
import re

from .week13_verify import _monty_pool
from .week15_verify import _portable

_DEFINITION = re.compile(r'^def\s+([A-Za-z_]\w*)\s*\(', re.M)
_EXAMPLE = re.compile(r'^\s*(?:>>>\s*|assert\s+|for\s+)?(\w+\(.*\))\s*(?:==|➞|→|=>|->)\s*(.+)$')


@lru_cache(maxsize=512)
def _examples(prompt):
    names = set(_DEFINITION.findall(prompt))
    if len(names) != 1 or re.search(r'\b(?:do not|never) (?:run|execute|call)\b', prompt, re.I):
        return None
    name, = names
    examples = []
    for line in prompt.splitlines():
        if len(line) > 1024 or not (match := _EXAMPLE.fullmatch(line)):
            continue
        try:
            call = ast.parse(match[1], mode='eval').body
            if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                    or call.func.id != name or call.keywords):
                continue
            args = tuple(map(ast.literal_eval, call.args))
            value = ast.literal_eval(match[2])
        except (ValueError, TypeError, RecursionError, SyntaxError):
            continue
        if _portable(args) and _portable(value) and type(value) is not float:
            examples.append((args, value))
            if len(examples) == 6:
                break
    return (name, examples) if examples else None


def contradicts_example(prompt, code):
    if len(prompt) > 16384 or len(code) > 16384 or not (contract := _examples(prompt)):
        return False
    name, examples = contract
    try:
        from pydantic_monty import MontyError
    except ImportError:
        return False
    try:
        pool = _monty_pool()
        if pool is None:
            return False
        with pool.checkout(limits={'max_memory': 2_000_000, 'max_recursion_depth': 40,
                                   'max_feed_duration_secs': 0.10}) as session:
            results = session.feed_run(f'{code}\n[{name}(*a) for a in _week15_examples]',
                                       inputs={'_week15_examples': [args for args, _ in examples]})
    except (MontyError, ValueError, OSError, TimeoutError, OverflowError, RecursionError, TypeError):
        return False
    if type(results) is not list or len(results) != len(examples):
        return False
    return any(_portable(result) and result != expected
               for result, (_, expected) in zip(results, examples, strict=True))
