"""Conservative Week 13 evidence from public prompt and draft source only."""
from __future__ import annotations

import ast
import atexit
import builtins
from functools import lru_cache
from importlib.metadata import version
import re
import symtable
import sys
from textwrap import dedent
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from .week12_policy import Draft, Request


_IDENT = r'[A-Za-z_]\w*'
_TARGET = re.compile(rf'^\s*\(?\s*({_IDENT}(?:\s*,\s*{_IDENT})*)\s*\)?\s*=.*?'
                     r'#\s*put solution in (?:this variable|these variables)\b', re.M | re.I)
_START = re.compile(r'^\s*#\s*SOLUTION START\s*$', re.M)
_ANSWER = re.compile(r'^\s*A:[^\S\n]*$', re.M)
_FENCE = re.compile(r'(?:^[ \t]*```(?:python|py)?[ \t]*\n(.*?)^[ \t]*```[ \t]*$|<code>(.*?)</code>)',
                    re.M | re.S | re.I)
# Public grader image in modal_exec.py, plus Keras from TensorFlow. Setup imports
# declare additional capabilities; unlisted dependencies are evidence, not proof.
_DS_MODULES = frozenset('numpy pandas scipy sklearn matplotlib seaborn torch tensorflow keras PIL gensim'.split())
_BUILTINS = frozenset(vars(builtins)) | {'__name__', '__file__', '__package__', '__builtins__'}


class _Fact(NamedTuple):
    kind: str
    shape: tuple[int, ...] | None = None
    columns: tuple[str, ...] | None = None


def _imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, alias.asname or alias.name.split('.')[0]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            for alias in node.names:
                yield f'{node.module}.{alias.name}', alias.asname or alias.name


def _parse(code):
    try:
        return ast.parse(code), symtable.symtable(code, '<draft>', 'exec')
    except (SyntaxError, ValueError, RecursionError):
        return None, None


def _bound(table):
    return {s.get_name() for s in table.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}


@lru_cache(maxsize=512)
def _fragment(prompt):
    marker = _TARGET.search(prompt)
    targets = tuple(n.strip() for n in marker[1].split(',')) if marker else ()
    boundary = marker or _START.search(prompt)
    before = prompt[:boundary.start()] if boundary else prompt
    answers = list(_ANSWER.finditer(before))
    if answers:
        before = before[answers[-1].end():]
    blocks = [m[1] if m[1] is not None else m[2] for m in _FENCE.finditer(before)]
    setup = '\n'.join(dedent(block) for block in blocks) if blocks else dedent(before).strip()
    if not setup or (not boundary and not answers):
        return targets, None, frozenset()
    tree, table = _parse(setup)
    if table is None:
        return targets, None, frozenset()
    return targets, tree, frozenset(_bound(table))


def _external_names(table, module_names):
    for symbol in table.get_symbols():
        if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in module_names:
            yield symbol.get_name()
    for child in table.get_children():
        yield from _external_names(child, module_names)


def _eager(node):
    """Walk evaluated portions of a straight-line statement, not lazy arms/scopes."""
    yield node
    if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.NamedExpr)):
        return
    if isinstance(node, ast.IfExp):
        yield from _eager(node.test)
        return
    if isinstance(node, ast.BoolOp):
        yield from _eager(node.values[0])
        return
    if isinstance(node, ast.Compare):
        yield from _eager(node.left)
        yield from _eager(node.comparators[0])
        return
    for child in ast.iter_child_nodes(node):
        yield from _eager(child)


def _unbound(body, table, initialized, locals_):
    children = {(s.get_name(), s.get_lineno()): s for s in table.get_children()}
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scope = children.get((stmt.name, stmt.lineno))
                if scope is not None:
                    assigned = {s.get_name() for s in scope.get_symbols() if s.is_local()}
                    args = {s.get_name() for s in scope.get_symbols() if s.is_parameter()}
                    if _unbound(stmt.body, scope, args, assigned):
                        return True
            initialized.add(stmt.name)
            continue
        if not isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Return,
                                 ast.Import, ast.ImportFrom, ast.Pass)):
            break
        if any(isinstance(n, ast.NamedExpr) for n in ast.walk(stmt)):
            break
        evaluated = stmt.value if isinstance(stmt, ast.AnnAssign) else stmt
        reads = ({n.id for n in _eager(evaluated) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
                 if evaluated is not None else set())
        if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            reads.add(stmt.target.id)
        if (reads & locals_) - initialized:
            return True
        initialized.update(name for _, name in _imports(stmt))
        if isinstance(stmt, ast.Assign) or isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets = stmt.targets if isinstance(stmt, ast.Assign) else (stmt.target,)
            initialized.update(n.id for target in targets for n in ast.walk(target)
                               if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
        if isinstance(stmt, ast.Return):
            break
    return False


def _literal(node, kind):
    if isinstance(node, ast.Constant) and type(node.value) is kind:
        return node.value
    return None


def _items(node, kind):
    if isinstance(node, (ast.List, ast.Tuple)):
        values = tuple(_literal(n, kind) for n in node.elts)
        if None not in values:
            return values
    return None


def _dimensions(nodes):
    values = tuple(_literal(n, int) for n in nodes)
    return values if all(v is not None and v >= 0 for v in values) else None


def _literal_shape(node):
    if isinstance(node, ast.Constant):
        return ()
    if isinstance(node, (ast.List, ast.Tuple)):
        if not node.elts:
            return (0,)
        first = _literal_shape(node.elts[0])
        if first is not None and all(_literal_shape(n) == first for n in node.elts[1:]):
            return (len(node.elts), *first)
    return None


def _dotted(node, facts, aliases):
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id if node.id in _BUILTINS and node.id not in facts else '')
    if isinstance(node, ast.Attribute):
        return f'{_dotted(node.value, facts, aliases)}.{node.attr}'
    return ''


def _infer(node, facts, aliases):
    if isinstance(node, ast.Name):
        return facts.get(node.id)
    if isinstance(node, ast.Constant) and node.value is not Ellipsis:
        return _Fact(type(node.value).__name__, ())
    if isinstance(node, (ast.List, ast.Tuple, ast.Dict, ast.Set)):
        return _Fact(type(node).__name__.lower(), _literal_shape(node))
    if not isinstance(node, ast.Call):
        return None
    name = _dotted(node.func, facts, aliases)
    if name in {'pandas.DataFrame', 'pandas.DataFrame.from_dict'}:
        cols = next((k.value for k in node.keywords if k.arg == 'columns'), None)
        data = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == 'data'), None)
        if cols is not None:
            columns = _items(cols, str)
        elif isinstance(data, ast.Dict) and (name == 'pandas.DataFrame' or not node.keywords):
            columns = tuple(_literal(k, str) for k in data.keys)
            if None in columns:
                columns = None
        else:
            columns = None
        return _Fact('DataFrame', columns=columns)
    if name == 'pandas.Series':
        return _Fact('Series')
    if name in {'list', 'tuple', 'dict', 'set', 'int', 'float', 'bool', 'str'}:
        return _Fact(name)
    if name in {'numpy.array', 'numpy.asarray', 'torch.tensor'} and node.args:
        kind = 'Tensor' if name.startswith('torch') else 'ndarray'
        shape = _literal_shape(node.args[0]) if not node.keywords else None
        return _Fact(kind, shape)
    if name in {'numpy.zeros', 'numpy.ones', 'numpy.empty'}:
        arg = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == 'shape'), None)
        dims = _dimensions(arg.elts if isinstance(arg, (ast.Tuple, ast.List)) else (arg,))
        return _Fact('ndarray', dims)
    if (isinstance(node.func, ast.Attribute) and node.func.attr == 'reshape'
            and isinstance(node.func.value, ast.Name) and node.args):
        source = facts.get(node.func.value.id)
        if source and source.kind in {'ndarray', 'Tensor'}:
            first = node.args[0]
            dims = _dimensions(first.elts if isinstance(first, (ast.Tuple, ast.List)) else node.args)
            return _Fact(source.kind, dims)
    return None


def _assign(target, fact, facts, aliases):
    if isinstance(target, ast.Name):
        facts[target.id] = fact
        aliases.pop(target.id, None)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for item in target.elts:
            _assign(item, None, facts, aliases)
    elif isinstance(target, ast.Starred):
        _assign(target.value, None, facts, aliases)
    elif isinstance(target, (ast.Subscript, ast.Attribute)) and isinstance(target.value, ast.Name):
        old = facts.get(target.value.id)
        if old and old.columns is not None:
            key = _literal(target.slice, str) if isinstance(target, ast.Subscript) else None
            columns = None if key is None else old.columns if key in old.columns else (*old.columns, key)
            updated = _Fact(old.kind, columns=columns)
            for name, fact in facts.items():
                if fact is old:
                    facts[name] = updated


def _facts(tree, facts, aliases, flags):
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            if any(name == '*' for _, name in _imports(stmt)):
                facts.clear()
                aliases.clear()
            else:
                for full, name in _imports(stmt):
                    facts.pop(name, None)
                    aliases[name] = full if isinstance(stmt, ast.ImportFrom) else (
                        full if any(a.asname == name for a in stmt.names) else name)
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            facts.pop(stmt.name, None)
            aliases.pop(stmt.name, None)
            continue
        if not isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Expr)):
            if not isinstance(stmt, (ast.Assert, ast.Pass)):
                facts.clear()
                aliases.clear()
            continue
        val = stmt.value
        if val is None:
            continue
        if flags is not None:
            for node in _eager(val):
                if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                    fact = facts.get(node.value.id)
                    if fact is None or fact.columns is None:
                        continue
                    key = _literal(node.slice, str)
                    cols = (key,) if key is not None else _items(node.slice, str)
                    if cols is not None and any(c not in fact.columns for c in cols):
                        flags.add('column_mismatch')
        fact = _infer(val, facts, aliases)
        # An opaque call can mutate a frame (including via an alias); don't retain its schema.
        if any(isinstance(n, ast.Call) for n in ast.walk(val)):
            for name, previous in facts.items():
                if previous is not None and previous.columns is not None:
                    facts[name] = _Fact(previous.kind)
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else (stmt.target,)
            for target in targets:
                if isinstance(target, (ast.Tuple, ast.List)) and isinstance(val, (ast.Tuple, ast.List)) and len(target.elts) == len(val.elts):
                    values = [_infer(v, facts, aliases) for v in val.elts]
                    for item, value in zip(target.elts, values):
                        _assign(item, value, facts, aliases)
                else:
                    _assign(target, fact, facts, aliases)


_TYPE_NAMES = {'numpy array': 'ndarray', 'numpy.ndarray': 'ndarray', 'np.ndarray': 'ndarray',
               'pandas dataframe': 'DataFrame', 'pandas.dataframe': 'DataFrame', 'pd.dataframe': 'DataFrame',
               'pandas series': 'Series', 'pandas.series': 'Series', 'pd.series': 'Series',
               'torch.tensor': 'Tensor', 'tensor': 'Tensor', 'ndarray': 'ndarray', 'dataframe': 'DataFrame',
               'series': 'Series', **{t: t for t in ('int', 'float', 'bool', 'str', 'list', 'tuple', 'set', 'dict')}}
_TYPE_PATTERN = '|'.join(map(re.escape, _TYPE_NAMES))


def _explicit_contracts(prompt, targets, facts, flags):
    for target in targets:
        fact = facts.get(target)
        if fact is None:
            continue
        t = re.escape(target)
        declared = re.search(rf'(?:\btype\(\s*{t}\s*\)\s*(?:==|is)|\bassert\s+isinstance\(\s*{t}\s*,|'
                             rf'^\s*{t}\s*:\s*(?:type\s+)?)[ \t]*(?i:({_TYPE_PATTERN}))(?![\w.])',
                             prompt, re.M)
        if declared is None and len(targets) == 1:
            declared = re.search(rf'\b(?:output|result) type\s+must be\s+(?:an?\s+)?({_TYPE_PATTERN})(?![\w.])',
                                 prompt, re.I)
        if declared and _TYPE_NAMES[declared[1].lower()] != fact.kind:
            flags.add('type_mismatch')
        if fact.shape is not None:
            dimensions = r'\(\s*(\d{1,12}(?:\s*,\s*\d{1,12})*\s*,?)\s*\)'
            shape = re.search(rf'(?:\b{t}\.shape\s*==|^\s*{t}\s*:\s*shape\s*=?)[ \t]*{dimensions}',
                              prompt, re.M)
            if shape is None and len(targets) == 1:
                shape = re.search(rf'\b(?:output|result) shape\s+must be\s+{dimensions}', prompt, re.I)
            if shape and tuple(int(n) for n in re.findall(r'\d+', shape[1])) != fact.shape:
                flags.add('shape_mismatch')
        if fact.columns is not None:
            cols = re.search(rf'(?:\blist\(\s*{t}\.columns\s*\)|\b{t}\.columns)\s*==\s*(\[[^\n\]]*\])', prompt)
            if cols:
                expected, _ = _parse(cols[1])
                names = _items(expected.body[0].value, str) if expected is not None else None
                if names is not None and names != fact.columns:
                    flags.add('column_mismatch')


def _missing_targets(tree, table, targets, setup_names):
    bound = _bound(table)
    existing = {s.get_name() for s in table.get_symbols() if s.is_referenced()} & setup_names
    placeholders, annotations, written = set(), set(), set()

    def visit(target, value):
        if (isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List))
                and len(target.elts) == len(value.elts)):
            for lhs, rhs in zip(target.elts, value.elts):
                visit(lhs, rhs)
            return
        for node in ast.walk(target):
            if not isinstance(node, ast.Name) or not isinstance(node.ctx, ast.Store):
                continue
            if value is None:
                annotations.add(node.id)
            else:
                written.add(node.id)
                if isinstance(value, ast.Constant) and value.value is Ellipsis:
                    placeholders.add(node.id)
                else:
                    placeholders.discard(node.id)

    for stmt in tree.body:
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            lhs = stmt.targets if isinstance(stmt, ast.Assign) else (stmt.target,)
            for target in lhs:
                visit(target, stmt.value)
    bound -= annotations - written
    return any(t in placeholders or t not in bound and t not in existing for t in targets)


# Each relation follows from the public transformation, without expected outputs or test fixtures.
@lru_cache(maxsize=512)
def _relation(prompt):
    signature = re.search(rf'^def ({_IDENT})\(', prompt, re.M)
    if signature is None:
        return None
    name = signature[1]
    description = ' '.join(prompt[:signature.start()].lower().split())
    if re.search(r'\bn-?th power of each (?:number|element) in (?:a|the) list\b', description):
        return name, (([2, -3], 3), ([5, 0], 3), ([2, -3, 5, 0], 3)), 'concat'
    if re.search(r'\bconvert (?:a|the|an input) list (?:in)?to a tuple\b', description):
        return name, (([2, -3],), ([5, 0],), ([2, -3, 5, 0],)), 'concat'
    if re.search(r'\bunion of (?:the elements of )?two (?:given )?tuples\b', description) and 'sorted order' in description:
        # Duplicating inputs or swapping the sides cannot change an ordered set union.
        return name, (((4, 1, 4), (3, 1)), ((1, 3, 1), (1, 4))), 'same'
    if re.search(r'\bsum of non-?repeated elements in (?:a|the) (?:given )?list\b', description):
        # A fresh number appearing twice contributes nothing; permutation preserves counts.
        return name, (([2, 7, 2, 4],), ([4, 2, 7, 2, 9, 9],)), 'same'
    if re.search(r'\bgreatest common divisor of two (?:positive )?integers\b', description):
        # Symmetry and Euclid's identity, without relying on the actual divisor.
        return name, ((42, 18), (18, 42), (18, 6)), 'same'
    if re.search(r'\bsplit (?:a|the) string into (?:individual )?characters\b', description):
        return name, (('ab',), ('cde',), ('abcde',)), 'concat'
    if 'check if the result string is palindrome' in description and 'characters in s that are equal to any character in c' in description:
        # Deletion commutes with reversal; palindrome status is invariant under reversal.
        return name, (('cabacbd', 'ca'), ('dbcabac', 'ac')), 'reverse'
    return None


@lru_cache(maxsize=1)
def _monty_pool():
    from pydantic_monty import Monty

    if version('pydantic-monty') != '1.7.0':
        return None
    pool = Monty(max_processes=1, checkout_timeout=0.5, request_timeout=1.5,
                 feed_duration_limit_grace=0.05)
    pool.__enter__()
    atexit.register(pool.__exit__, None, None, None)
    return pool


@lru_cache(maxsize=8192)
def _metamorphic(prompt, code):
    relation = _relation(prompt)
    if relation is None or len(code) > 16_384:
        return 'abstain'
    name, inputs, mode = relation
    tree, _ = _parse(code)
    if tree is None or not any(isinstance(n, ast.FunctionDef) and n.name == name for n in tree.body):
        return 'abstain'
    try:
        from pydantic_monty import MontyError
    except ImportError:
        return 'abstain'
    try:
        pool = _monty_pool()
        if pool is None:
            return 'abstain'
        # Only trusted literals are interpolated. No OS policy, callbacks, or external modules.
        probes = ', '.join(f'{name}(*{args!r})' for args in inputs)
        with pool.checkout(limits={'max_memory': 2_000_000, 'max_recursion_depth': 40,
                                    'max_feed_duration_secs': 0.10}) as session:
            outputs = session.feed_run(f'{code}\n({probes})')
    except (MontyError, ImportError, OSError, TimeoutError):
        return 'abstain'
    if mode == 'same':
        holds = all(value == outputs[0] for value in outputs[1:])
    elif mode == 'concat':
        a, b, c = outputs
        if type(a) is not type(b) or type(a) is not type(c) or type(a) not in (tuple, list):
            return 'abstain'
        holds = a + b == c
    else:
        if not all(type(o) is tuple and len(o) == 2 and type(o[0]) is str and type(o[1]) is bool for o in outputs):
            return 'abstain'
        holds = (outputs[0][0][::-1], outputs[0][1]) == outputs[1]
    return 'pass' if holds else 'violation'


def metamorphic_status(req: Request, draft: Draft) -> str:
    """Return pass, violation or abstain; pass means a relation held, not correctness."""
    if req.kind not in {'function', 'unknown'} or not draft.compile_ok or draft.truncated:
        return 'abstain'
    if _relation(req.prompt) is None:
        return 'abstain'
    return _metamorphic(req.prompt, draft.code)


def inspect_draft(req: Request, draft: Draft, *, metamorphic: bool = True) -> tuple[str, ...]:
    """Return sorted verifier evidence; no flag is a hidden-test verdict."""
    is_fragment = req.kind == 'fragment' or req.kind == 'unknown' and (
        _TARGET.search(req.prompt) is not None or _START.search(req.prompt) is not None)
    if not is_fragment:
        return ('metamorphic_violation',) if metamorphic and metamorphic_status(req, draft) == 'violation' else ()
    return _inspect_fragment(req.prompt, draft.code, draft.compile_ok)


@lru_cache(maxsize=8192)
def _inspect_fragment(prompt, code, compile_ok):
    tree, table = _parse(code)
    if tree is None or not compile_ok:
        return ('syntax_error',)
    targets, setup, setup_names = _fragment(prompt)
    flags = set()
    allowed = sys.stdlib_module_names | _DS_MODULES
    if setup is not None:
        allowed |= {full.split('.')[0] for full, _ in _imports(setup)}
    if (any(full.split('.')[0] not in allowed for full, _ in _imports(tree))
            or any(isinstance(n, ast.ImportFrom) and n.level for n in ast.walk(tree))):
        flags.add('forbidden_dependency')
    if _missing_targets(tree, table, targets, setup_names):
        flags.add('missing_target')
    bound = _bound(table)
    available = _BUILTINS | setup_names | bound
    if _unbound(tree.body, table, set(_BUILTINS | setup_names), bound):
        flags.add('unbound_name')
    if setup is not None:
        # Setup namespace may be dynamic (star imports, exec, notebook magics, etc.).
        dynamic = any(name == '*' for source in (setup, tree) for _, name in _imports(source))
        dynamic |= any(isinstance(n, ast.Name) and n.id in {'exec', 'eval', 'globals', 'locals'}
                       for source in (setup, tree) for n in ast.walk(source))
        if not dynamic and next(_external_names(table, available), None) is not None:
            flags.add('unknown_name')
    facts, aliases = {}, {}
    if setup is not None:
        _facts(setup, facts, aliases, None)
    _facts(tree, facts, aliases, flags)
    _explicit_contracts(prompt, targets, facts, flags)
    return tuple(sorted(flags))
