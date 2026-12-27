"""Small, description-guided synthesis over literal public assertions."""
from __future__ import annotations

import ast
import math
import operator
import re
from itertools import product
from typing import NamedTuple


class _Example(NamedTuple):
    args: tuple
    expected: object
    wrapper: str = ''
    tolerances: tuple[float, float] = (0.0, 0.0)


class _Form(NamedTuple):
    text: str
    values: tuple
    used: int


_NUMBERS = (int, float)
_SEQUENCES = (list, tuple, str)
_COMPARE = {'>': operator.gt, '>=': operator.ge, '<': operator.lt, '<=': operator.le}
_WORD_NUMBERS = dict(zip('zero one two three four five six seven eight nine ten'.split(), range(11)))


def _bounded(value, depth=0):
    kind = type(value)
    if kind is int:
        return value.bit_length() <= 256
    if kind is float:
        return math.isfinite(value) and abs(value) <= 1e60
    if kind is str:
        return len(value) <= 512
    if kind in (bool, type(None)):
        return True
    if depth >= 8 or kind not in (list, tuple, set, dict) or len(value) > 128:
        return False
    if kind is dict:
        return all(_bounded(k, depth + 1) and _bounded(v, depth + 1) for k, v in value.items())
    return all(_bounded(element, depth + 1) for element in value)


def _literal(node):
    value = ast.literal_eval(node)
    if not _bounded(value):
        raise ValueError
    return value


def _call(node, name=None):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and (name is None or node.func.id == name) and not node.keywords)


def _comparison(node):
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
        left, right = node.left, node.comparators[0]
        for lhs, rhs in ((left, right), (right, left)):
            if _call(lhs, 'set') and len(lhs.args) == 1 and _call(lhs.args[0]):
                if _call(rhs, 'set') and len(rhs.args) == 1:
                    rhs = rhs.args[0]
                expected = _literal(rhs)
                set(expected)  # Verify hashability without changing the result-type hint.
                return lhs.args[0], expected, 'set', (0.0, 0.0)
            if _call(lhs) and lhs.func.id != 'set':
                return lhs, _literal(rhs), '', (0.0, 0.0)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'isclose':
        module = node.func.value
        if isinstance(module, ast.Name) and module.id == 'math' and len(node.args) == 2:
            opts = {'rel_tol': 1e-9, 'abs_tol': 0.0}
            keys = set()
            for kw in node.keywords:
                if kw.arg not in opts or kw.arg in keys:
                    raise ValueError
                keys.add(kw.arg)
                tolerance = _literal(kw.value)
                if type(tolerance) not in _NUMBERS or not 0 <= tolerance <= 0.01:
                    raise ValueError
                opts[kw.arg] = tolerance
            lhs, rhs = node.args
            if not _call(lhs):
                lhs, rhs = rhs, lhs
            target = _literal(rhs)
            if _call(lhs) and type(target) in _NUMBERS:
                return lhs, target, 'close', (opts['rel_tol'], opts['abs_tol'])
    if _call(node):
        return node, True, '', (0.0, 0.0)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) and _call(node.operand):
        return node.operand, False, '', (0.0, 0.0)
    raise ValueError


def _examples(checks):
    if not checks or len(checks) > 12 or sum(map(len, checks)) > 16_384:
        raise ValueError
    entry = None
    examples = []
    for check in checks:
        for node in ast.parse(check.strip()).body:
            if isinstance(node, ast.Import) and all(a.name == 'math' and a.asname is None for a in node.names):
                continue
            if not isinstance(node, ast.Assert) or len(examples) == 12:
                raise ValueError
            call, expected, wrapper, tolerances = _comparison(node.test)
            if entry is None:
                entry = call.func.id
            if call.func.id != entry or not 1 <= len(call.args) <= 4:
                raise ValueError
            example = _Example(tuple(map(_literal, call.args)), expected, wrapper, tolerances)
            if example not in examples:
                examples.append(example)
    if len(examples) < 2 or len({len(e.args) for e in examples}) != 1:
        raise ValueError
    if all(e.args == examples[0].args for e in examples) or all(e.expected == examples[0].expected for e in examples):
        raise ValueError
    return entry, examples


def _signature(prompt, entry, arity):
    match = re.search(rf'^\s*def\s+{re.escape(entry)}\([^\n]*\)[^\n]*?:[ \t]*(?:#.*)?$', prompt, re.M)
    if match is None:
        if re.search(r'^\s*(?:async\s+)?def\s+', prompt, re.M):
            raise ValueError
        names = tuple(f'arg{i}' for i in range(arity))
        return names, ', '.join(names)
    args = ast.parse(match[0].strip() + '\n    pass').body[0].args
    positional = args.posonlyargs + args.args
    if (len(positional) != arity or args.vararg or args.kwarg or args.kwonlyargs):
        raise ValueError
    names = tuple(arg.arg for arg in positional)
    start = arity - len(args.defaults)
    fields = list(names[:start]) + [f'{n}={_literal(d)!r}' for n, d in zip(names[start:], args.defaults)]
    if args.posonlyargs:
        fields.insert(len(args.posonlyargs), '/')
    return names, ', '.join(fields)


def _matches(form, examples, full):
    if form.used != full:
        return False
    try:
        for value, example in zip(form.values, examples):
            expected = example.expected
            if example.wrapper == 'set':
                if set(value) != set(expected):
                    return False
            elif example.wrapper == 'close':
                if not math.isclose(value, expected, rel_tol=example.tolerances[0], abs_tol=example.tolerances[1]):
                    return False
            elif (type(expected) is bool) != (type(value) is bool) or value != expected:
                return False
    except (ArithmeticError, TypeError, ValueError):
        return False
    return True


def _form(text, fn, *args):
    used = 0
    for arg in args:
        used |= arg.used
    try:
        values = tuple(fn(*row) for row in zip(*(arg.values for arg in args)))
    except (ArithmeticError, IndexError, TypeError, ValueError):
        return None
    return _Form(text, values, used)


def _power(base, exponent):
    if abs(exponent) > 32 or (abs(base) > 1e12 and abs(exponent) > 2):
        raise ValueError
    return base ** exponent


def _numbers(prose):
    tokens = re.findall(r'(?<![\w.])-?\d{1,2}(?!\w|\.\d)|\b(?:' + '|'.join(_WORD_NUMBERS) + r')\b', prose)
    return tuple(dict.fromkeys(_WORD_NUMBERS[t] if t in _WORD_NUMBERS else int(t) for t in tokens))[:6]


def _monomials(args):
    # Shape measurements usually reduce to a small coefficient times a product of powers.
    # Enumerate that algebraic family, not shape-specific formula templates.
    coefficients = ((1, 1), (2, 1), (3, 1), (4, 1), (6, 1), (1, 2), (1, 3), (4, 3))
    for powers in product((1, 2, 3), repeat=len(args)):
        if sum(powers) > 4:
            continue
        text = ' * '.join(a.text if k == 1 else f'{a.text} ** {k}' for a, k in zip(args, powers))
        core = _form(text, lambda *v: math.prod(_power(x, k) for x, k in zip(v, powers)), *args)
        if core is None:
            continue
        for pi in (False, True):
            for scale, divisor in coefficients:
                factor = ('math.pi * ' if pi else '') + (f'{scale} * ' if scale != 1 else '')
                tail = f' / {divisor}' if divisor != 1 else ''
                c = scale * math.pi if pi else scale
                values = tuple(c * v / divisor if divisor != 1 else c * v for v in core.values)
                yield _Form(f'{factor}({text}){tail}', values, core.used)


def _arithmetic(prose, args, size):
    if not all(all(type(x) in _NUMBERS for x in a.values) and len(set(a.values)) > 1 for a in args):
        return
    operations = []
    constants = _numbers(prose)
    general_power = bool(re.search(r'\b(?:power\w*|exponent\w*)\b|\*\*', prose))
    floor = bool(re.search(r'//|\bfloor\b|\binteger quotient\b', prose))
    if re.search(r'\b(?:area|volume|perimeter|circumference)\b', prose) and size >= 3:
        yield from _monomials(args)
    for pattern, symbol, fn in (
        (r'\b(?:sum|add(?:ed|ition)?|plus|total|increas\w*)\b|\+', '+', operator.add),
        (r'\b(?:subtract\w*|difference|minus|less|decreas\w*)\b| - ', '-', operator.sub),
        (r'\b(?:product|multipl\w*|times|twice|double|triple)\b|(?<!\*)\*(?!\*)', '*', operator.mul),
        (r'\b(?:fraction|divid\w*|quotient|ratio|average|mean|half)\b|/',
         '//' if floor else '/', operator.floordiv if floor else operator.truediv),
        (r'\b(?:power\w*|squares?|squared|cubed?|exponent\w*|root)\b|\*\*', '**', _power),
        (r'\b(?:modulo|remainder)\b|%', '%', operator.mod),
    ):
        if re.search(pattern, prose):
            operations.append((symbol, fn))
    exponents = tuple(k for cue, k in ((r'\bsquare[ds]?\b', 2), (r'\bcubed?\b', 3), (r'\broot\b', 0.5))
                      if re.search(cue, prose))
    constants += exponents
    if re.search(r'\b(?:twice|double|half)\b', prose):
        constants += (2,)
    if re.search(r'\btriple\b', prose):
        constants += (3,)
    if re.search(r'\bclosest smaller\b', prose):
        operations.append(('-', operator.sub))
        constants += (1,)
    absolute = bool(re.search(r'\b(?:absolute|distance)\b', prose))
    if absolute:
        for arg in args:
            yield _form(f'abs({arg.text})', abs, arg)
    if not operations:
        return
    levels = [args + tuple(_Form(repr(k), (k,) * size, 0) for k in dict.fromkeys(constants))]
    seen = {(tuple(map(type, a.values)), a.values, a.used) for a in levels[0]}
    budget = 3200
    # Limit the search to expressions with at most three binary operators.
    for depth in range(1, 4):
        level = []
        for i in range(depth):
            for a, b in product(levels[i], levels[depth - 1 - i]):
                if not (a.used | b.used):
                    continue
                for symbol, fn in operations:
                    if symbol in ('+', '*') and a.text > b.text:
                        continue
                    if symbol in ('-', '/', '//', '%') and a.text == b.text:
                        continue
                    if symbol == '**' and not general_power and (b.used or b.values[0] not in exponents):
                        continue
                    budget -= 1
                    if budget < 0:
                        return
                    term = _form(f'({a.text} {symbol} {b.text})', fn, a, b)
                    if term is None or not all(type(v) in _NUMBERS and _bounded(v) for v in term.values):
                        continue
                    key = (tuple(map(type, term.values)), term.values, term.used)
                    if key in seen:
                        continue
                    seen.add(key)
                    level.append(term)
                    if absolute:
                        yield _form(f'abs({term.text})', abs, term)
                    yield term
        levels.append(tuple(level))


def _predicate(prose, item, references):
    for word, symbol in (('positive', '>'), ('negative', '<'), ('non-?negative', '>='), ('non-?positive', '<=')):
        if re.search(rf'(?<![\w-]){word}(?!\w)', prose):
            yield f'{item} {symbol} 0', lambda x, s=symbol: _COMPARE[s](x, 0), ()
    for word, remainder in (('even', 0), ('odd', 1), ('uneven', 1)):
        if re.search(rf'\b{word}\b', prose):
            yield f'{item} % 2 == {remainder}', lambda x, r=remainder: x % 2 == r, ()
    comparison = re.search(r'\b(at least|at most|greater than|more than|less than|fewer than|longer than|shorter than)\b', prose)
    if comparison:
        symbol = {'at least': '>=', 'at most': '<='}.get(comparison[1],
                 '<' if comparison[1] in {'less than', 'fewer than', 'shorter than'} else '>')
        measure = bool(re.search(r'\b(?:length|characters? long|longer|shorter)\b', prose))
        expression = f'len({item})' if measure else item
        for val in _numbers(prose[comparison.end():]):
            yield f'{expression} {symbol} {val}', lambda x, v=val: _COMPARE[symbol](len(x) if measure else x, v), ()
        for ref in references:
            if all(type(v) in _NUMBERS for v in ref.values):
                yield f'{expression} {symbol} {ref.text}', lambda x, v: _COMPARE[symbol](len(x) if measure else x, v), (ref,)
    if re.search(r'\b(?:divisible|multiples? of)\b', prose):
        for value in _numbers(prose):
            if value:
                yield f'{item} % {value} == 0', lambda x, v=value: x % v == 0, ()
        for ref in references:
            if all(type(v) is int for v in ref.values):
                yield f'{item} % {ref.text} == 0', lambda x, v: x % v == 0, (ref,)
    if re.search(r'\b(?:shared|common|present|contains?|belong\w*|appear\w*)\b', prose):
        for ref in references:
            if 'substring' in prose and all(type(v) is str for v in ref.values):
                yield f'{ref.text} in {item}', lambda values, x: x in values, (ref,)
            elif all(type(v) in _SEQUENCES + (set, dict) for v in ref.values):
                yield f'{item} in {ref.text}', lambda x, values: x in values, (ref,)


def _split(prose, source, references, delimiters):
    text = source.text
    strings = all(type(v) is str for v in source.values)
    if strings and re.search(r'\b(?:split|separat\w*|tokens?|words?|lines?)\b', prose):
        if re.search(r'\bcharacters?\b', prose) and not re.search(r'\b(?:length|characters? long)\b', prose):
            yield _form(f'list({text})', list, source)
        separators = {'comma': ',', 'colon': ':', 'semicolon': ';', 'hyphen': '-', 'underscore': '_',
                      'tab': '\t', 'newline': '\n', 'slash': '/', 'period': '.', 'pipe': '|'}
        for word, sep in separators.items():
            if re.search(rf'\b{word}s?\b', prose):
                yield _form(f'{text}.split({sep!r})', lambda s: s.split(sep), source)
        for sep in delimiters:
            yield _form(f'{text}.split({sep!r})', lambda s: s.split(sep), source)
        if re.search(r'\blines?\b', prose):
            yield _form(f'{text}.splitlines()', str.splitlines, source)
        if re.search(r'\b(?:words?|tokens?|spaces?|whitespace|split)\b', prose):
            yield _form(f'{text}.split()', str.split, source)
        for sep in references:
            if all(type(v) is str for v in sep.values):
                yield _form(f'{text}.split({sep.text})', str.split, source, sep)
    if re.search(r'\b(?:split|parts?)\b', prose):
        for ref in references:
            if all(type(v) is int for v in ref.values):
                yield _form(f'({text}[:{ref.text}], {text}[{ref.text}:])', lambda s, n: (s[:n], s[n:]), source, ref)


def _natural_range(prose, arg):
    if (not re.search(r'\bfirst\b.*\b(?:natural numbers|positive integers|positive numbers)\b', prose)
            or not all(type(n) is int and 0 <= n <= 512 for n in arg.values)):
        return None
    if re.search(r'\beven\b', prose):
        return _form(f'range(2, 2 * {arg.text} + 1, 2)', lambda n: range(2, 2 * n + 1, 2), arg)
    if re.search(r'\bodd\b', prose):
        return _form(f'range(1, 2 * {arg.text}, 2)', lambda n: range(1, 2 * n, 2), arg)
    return _form(f'range(1, {arg.text} + 1)', lambda n: range(1, n + 1), arg)


def _sequence(prose, source, refs, output, item, *, progression=False, delimiters=(), unordered=False):
    text = source.text
    split = [form for form in _split(prose, source, refs, delimiters) if form is not None]
    if re.search(r'\b(?:split|separat\w*|tokens?)\b', prose):
        yield from split
    bases = [*split, source] if re.search(r'\bwords?\b', prose) else [source]
    if (output is str and all(type(x) is str for x in source.values)
            and re.search(r'\b(?:capital|uppercase|upper-case|camel\s*case)\w*\b', prose)
            and re.search(r'\b(?:space[sd]?|separat\w*|split\w*)\b', prose)):
        expr = f"''.join(' ' + {item} if {item}.isupper() else {item} for {item} in {text}[1:])"
        yield _form(f'{text}[:1] + {expr}', lambda s: s[:1] + ''.join(
            ' ' + c if c.isupper() else c for c in s[1:]), source)
    distinct = (bool(re.search(r'\b(?:unique|distinct|duplicate\w*|deduplicat\w*|non[- ]?repeat\w*)\b', prose))
                or unordered and bool(re.search(r'\b(?:shared|common|intersection)\b', prose)))
    if distinct and output is bool:
        test = '!=' if re.search(r'\b(?:any|contains?)\b.*\bduplicates?\b', prose) else '=='
        yield _form(f'len(set({text})) {test} len({text})',
                    lambda s: (len(set(s)) == len(s)) == (test == '=='), source)
        return
    reducing = []
    for cue, name, fn in (
        (r'\b(?:sum|total)\b', 'sum', sum), (r'\bproduct\b', 'math.prod', math.prod),
        (r'\b(?:count|number of|length)\b', 'len', len),
        (r'\b(?:min(?:imum)?|smallest|shortest)\b', 'min', min),
        (r'\b(?:max(?:imum)?|largest|longest)\b', 'max', max),
    ):
        if re.search(cue, prose):
            reducing.append((name, fn))
    remove = bool(re.search(r'\b(?:remove|exclude|without|omit)\b', prose))
    positional = bool(re.search(r'\b(?:indices|index|positions?)\b', prose))
    parity = re.search(r'\b(even|odd)\b', prose)
    if positional and parity and output in _SEQUENCES:
        start = int((parity[1] == 'odd') != remove)
        yield _form(f'{text}[{start}::2]', lambda s: s[start::2], source)

    for base in bases:
        variants = []
        predicates = () if progression else tuple(_predicate(prose, item, refs))
        for predicate, pred, required in predicates:
            if remove:
                predicate = f'not ({predicate})'
                pred = lambda x, *v, p=pred: not p(x, *v)
            if positional and parity:
                index = item + '_i'
                if index in {ref.text for ref in refs} | {source.text}:
                    continue
                start = int(parity[1] == 'odd')
                if remove:
                    start ^= 1
                expr = f'[{item} for {index}, {item} in enumerate({base.text}) if {predicate} and {index} % 2 == {start}]'
                form = _form(expr, lambda s, *v: [x for i, x in enumerate(s) if i % 2 == start and pred(x, *v)],
                             base, *required)
            else:
                form = _form(f'[{item} for {item} in {base.text} if {predicate}]',
                             lambda values, *v: [x for x in values if pred(x, *v)], base, *required)
            if form is not None:
                variants.append(form)
        if not predicates or output is bool or positional:
            variants.append(base)
        if distinct:
            variants = [result for seq in variants if (result := _form(
                f'list(dict.fromkeys({seq.text}))', lambda s: list(dict.fromkeys(s)), seq)) is not None]
        if re.search(r'\b(?:length|square[ds]?|cubed?|round\w*|absolute)\b', prose):
            transforms = (
                (r'\blength\b', f'len({item})', len), (r'\bsquare[ds]?\b', f'{item} ** 2', lambda x: x ** 2),
                (r'\bcubed?\b', f'{item} ** 3', lambda x: x ** 3), (r'\bround\w*\b', f'round({item})', round),
                (r'\babsolute\b', f'abs({item})', abs),
            )
            mapped = []
            for cue, expr, fn in transforms:
                if re.search(cue, prose):
                    mapped.extend(result for seq in variants if (result := _form(
                        f'[{expr} for {item} in {seq.text}]', lambda s: [fn(x) for x in s], seq)) is not None)
            variants = mapped + variants
        if re.search(r'\b(?:inside|within|range|indices?|positions?)\b', prose):
            cuts = [r for r in refs if all(type(v) is int for v in r.values)]
            if len(cuts) == 2:
                lo, hi = cuts
                for end in (1, 0):
                    expr = f'{lo.text}:{hi.text}' + (' + 1' if end else '')
                    form = _form(f'{base.text}[{expr}]', lambda s, i, j: s[i:j + end], base, lo, hi)
                    if form is not None:
                        variants.append(form)
        if re.search(r'\b(?:sort\w*|ascending|descending)\b', prose):
            reverse = bool(re.search(r'\bdescending\b', prose))
            extra = ', reverse=True' if reverse else ''
            form = _form(f'sorted({base.text}{extra})', lambda s: sorted(s, reverse=reverse), base)
            if form is not None:
                variants.append(form)
        for seq in variants:
            if output in _NUMBERS:
                for name, fn in reducing:
                    expr = seq.text
                    if expr.startswith('list(dict.fromkeys('):
                        expr = expr[5:-1]
                    elif expr.startswith('[') and name != 'len':
                        expr = expr[1:-1]
                    yield _form(f'{name}({expr})', fn, seq)
                if re.search(r'\b(?:average|mean)\b', prose):
                    yield _form(f'(sum({seq.text}) / len({seq.text}))', lambda s: sum(s) / len(s), seq)
            elif seq is not source:
                if output is str:
                    yield _form(f"''.join({seq.text})", ''.join, seq)
                elif output in (list, tuple, set):
                    yield seq if all(type(v) is output for v in seq.values) else _form(
                        f'{output.__name__}({seq.text})', output, seq)
        if output is bool:
            for predicate, pred, required in _predicate(prose, item, refs):
                for name, fn in (('all', all), ('any', any)):
                    if (name == 'all') != bool(re.search(r'\b(?:all|every|each)\b', prose)):
                        continue
                    yield _form(f'{name}({predicate} for {item} in {base.text})',
                                lambda s, *v: fn(pred(x, *v) for x in s), base, *required)


def synthesize(prompt: str, checks: tuple[str, ...]) -> str | None:
    """Return a bounded, example-consistent function, or abstain. Never execute source."""
    if len(prompt) > 16_384:
        return None
    description = re.split(r'^\s*(?:Examples?:|Function signature:|Constraints:|def\s|assert\s|```)'
                           r'|\b(?:for example|for instance|e\.g\.)',
                           prompt, maxsplit=1, flags=re.M | re.I)[0]
    if not description.strip():
        return None
    try:
        entry, examples = _examples(checks)
        names, signature = _signature(prompt, entry, len(examples[0].args))
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None
    args = tuple(_Form(n, tuple(col), 1 << i) for i, (n, col) in enumerate(zip(names, zip(*(e.args for e in examples)))))
    full = (1 << len(args)) - 1
    output = type(examples[0].expected)
    prose = description.lower()
    delimiters = tuple(sep for _, sep in re.findall(
        r"""\b(?:by|on|at|delimiter|separator)\b[^'"\n.]{0,24}(['"])([^'"\n]{1,8})\1""", description, re.I))
    unordered = all(e.wrapper == 'set' for e in examples)
    item = '_item'
    while item in names or item == entry:
        item += '_'

    def forms():
        for arg in args:
            refs = tuple(ref for ref in args if ref is not arg)
            if all(type(x) in _SEQUENCES for x in arg.values):
                yield from _sequence(prose, arg, refs, output, item, delimiters=delimiters, unordered=unordered)
            if output in _NUMBERS and (progression := _natural_range(prose, arg)) is not None:
                yield from _sequence(prose, progression, refs, output, item, progression=True)
            if output is bool:
                for expr, pred, required in _predicate(prose, arg.text, refs):
                    yield _form(expr, pred, arg, *required)
        if output in _NUMBERS:
            yield from _arithmetic(prose, args, len(examples))

    if not re.search(r'\b(?:subsequence|contiguous|recursive|nested|per-digit|partitions?)\b', prose):
        for form in forms():
            if form is None or not _matches(form, examples, full):
                continue
            # Do not let parameter or entry names shadow generated builtin calls.
            if any(re.search(rf'\b{re.escape(n)}\s*(?:\(|\.fromkeys\b)', form.text) for n in (*names, entry)):
                continue
            needs_math = 'math.' in form.text
            if needs_math and 'math' in (*names, entry):
                continue
            prefix = 'import math\n\n' if needs_math else ''
            return f'{prefix}def {entry}({signature}):\n    return {form.text}\n'
    return None
