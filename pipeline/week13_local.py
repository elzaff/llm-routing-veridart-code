"""Offline replay of local patch agreement. No specialist answers or weights required."""
from __future__ import annotations

import argparse
import ast
from hashlib import sha256
import json
from time import perf_counter

from .week12_data import MAIN, ROOT, _frozen
from .week12_report import _paired, _write_csv
from .week13_mutate import repair
from .week13_recovery import OUT as RECOVERY
from .week13_recovery import Candidates, Recovery, WEEK, grade, plan, reference, report, run_archives
from .week13_repair import score
from .week13_synthesize import _examples
from .week13_wasi import DIGEST

OUT = WEEK / 'results_local'
POLICIES = ('guarded_hybrid', 'local_after', 'local_first', 'draft_after', 'two_pass', 'agreement')
MIXED = ('guarded_hybrid', 'specialist_all', 'specialist_selective')


def _definition(code, entry):
    """Isolate a single definition. Don't mutate a model's own test harness."""
    if len(code) > 16384:
        return None
    try:
        tree = ast.parse(code)
        functions = [s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == entry]
        if len(functions) != 1 or functions[0].decorator_list or sum(1 for _ in ast.walk(tree)) > 600:
            return None
        fn = functions[0]
        if ast.get_docstring(fn) is not None and len(fn.body) > 1:
            fn.body.pop(0)
        return fn
    except (SyntaxError, ValueError, RecursionError):
        return None


def _arithmetic(pool, public, fn):
    """Try one operator substitution. No constants fitted to example outputs."""
    try:
        entry, examples = _examples(public.checks)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None
    if (entry != public.entry or len(examples) < 3 or any(
            e.wrapper or type(e.expected) is not int or any(type(x) is not int for x in e.args)
            for e in examples)):
        return None
    if len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return):
        return None
    expr = fn.body[0].value
    if not isinstance(expr, ast.BinOp):
        return None
    allowed = (ast.BinOp, ast.UnaryOp, ast.USub, ast.UAdd, ast.Name, ast.Load, ast.Constant,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
    nodes = list(ast.walk(expr))
    if (len(nodes) > 48 or any(not isinstance(node, allowed) for node in nodes)
            or any(isinstance(n, ast.Constant) and type(n.value) not in (int, float) for n in nodes)):
        return None
    checks = '\n'.join(public.checks)
    if score(pool, ast.unparse(fn), entry, checks) == 'pass':
        return None
    solution = None
    deadline = perf_counter() + 0.65
    for node in nodes:
        if not isinstance(node, ast.BinOp):
            continue
        original = node.op
        for op in (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod):
            if isinstance(original, op):
                continue
            if perf_counter() >= deadline:
                return None
            node.op = op()
            candidate = ast.unparse(fn)
            node.op = original
            if score(pool, candidate, entry, checks) == 'pass':
                if solution is not None:
                    return None  # Examples cannot separate multiple plausible edits.
                solution = candidate
    return solution


def _neighbors(value):
    if type(value) is int and abs(value) < 10000:
        yield value - 1
        yield value + 1
    elif isinstance(value, (list, tuple, str)) and 0 < len(value) < 128:
        yield value[::-1]
        yield value[1:]
        yield value[:-1]
        yield value + value[:1]


def _probes(public):
    """Perturb just the arguments, never reuse expected answers as an oracle."""
    if sum(map(len, public.checks)) > 16384:
        return ()
    inputs = []
    try:
        for stmt in ast.walk(ast.parse('\n'.join(public.checks))):
            if not isinstance(stmt, ast.Assert):
                continue
            for call in ast.walk(stmt.test):
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                        and call.func.id == public.entry and not call.keywords):
                    inputs.append(tuple(ast.literal_eval(arg) for arg in call.args))
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return ()
    seen = {repr(args) for args in inputs}
    probes = []
    for args in inputs:
        for i, arg in enumerate(args):
            for change in _neighbors(arg):
                probe = repr((*args[:i], change, *args[i + 1:]))
                if probe not in seen and len(probe) <= 2048:
                    probes.append(probe)
                    seen.add(probe)
                    if len(probes) == 8:
                        return probes
    return probes


def _agree(sandbox, public, left, right):
    probes = _probes(public)
    if len(probes) < 3:
        return False
    # Separate globals and fresh literal arguments: in-place edits must not affect the other run.
    checks = f'other = {{}}\nexec({right!r}, other)\n'
    for args in probes:
        checks += (f'a = {public.entry}(*{args})\nb = other[{public.entry!r}](*{args})\n'
                   'assert type(a) is type(b) and a == b\n')
    return sandbox.score(left, public.entry, checks) == 'pass'


class LocalRouter(Candidates):
    def __init__(self, pool, sandbox):
        super().__init__(pool, sandbox, {'rows': []})
        self.patches = {}
        self.agreements = {}
        self.attempts = []

    def patch(self, public, draft):
        key = (public, draft.code)
        if key not in self.patches:
            start = perf_counter()
            fn = _definition(draft.code, public.entry)
            patch = None
            if fn is not None:
                patch = (repair(self.pool, ast.unparse(fn), public.checks) if public.repair
                         else _arithmetic(self.pool, public, fn))
            status = self.validate(public, patch) if patch else 'abstain'
            self.patches[key] = patch if status == 'pass' else None
            self.attempts.append(dict(request_sha256=public.digest,
                                      draft_sha256=sha256(draft.code.encode()).hexdigest(),
                                      code=patch, public=status, seconds=perf_counter() - start))
        return self.patches[key]

    def early(self, public, first, *, check_neighbors=True):
        source = self.propose(public)
        if not source or not (patch := self.patch(public, first)):
            return None
        if not check_neighbors:
            return Recovery('two_pass', source, 1)
        key = public, source, patch
        if key not in self.agreements:
            self.agreements[key] = _agree(self.sandbox, public, source, patch)
        if self.agreements[key]:
            return Recovery('agreement', source, 1)
        return None

    def choose(self, policy, public, first, second):
        if policy in ('local_after', 'local_first'):
            return super().choose(policy, public, first, second)
        if public is None or first.valid:
            return None
        if policy not in ('draft_after', 'two_pass', 'agreement'):
            raise ValueError('Unknown local policy')
        if policy != 'draft_after' and (decision := self.early(public, first, check_neighbors=policy == 'agreement')):
            return decision
        fallback = second()
        if fallback.valid:
            return None
        if source := self.propose(public):
            return Recovery('mutation' if public.repair else 'synthesis', source, 2)
        for name, draft in (('second_patch', fallback), ('first_patch', first)):
            if patch := self.patch(public, draft):
                return Recovery(name, patch, 2)
        return None


class MixedRouter:
    """Optional comparison. A specialist replaces, never follows, the second Qwen draft."""

    def __init__(self, local, cache):
        self.local = local
        self.specialist = Candidates(local.pool, local.sandbox, cache)

    def choose(self, policy, public, first, second):
        if public is None or first.valid:
            return None
        if not public.repair:
            return self.local.choose('draft_after', public, first, second)
        if policy == 'specialist_selective' and (early := self.local.early(public, first)):
            return early
        return self.specialist.choose('combined', public, first, second)


def evaluate(dataset, cases, sandbox, pool, *, mixed=False):
    root = ROOT if dataset == 'pilot' else MAIN
    tasks = {t['task_id']: t for t in map(json.loads, _frozen(root / 'tasks.jsonl'))}
    baseline = reference(dataset, cases)
    router = LocalRouter(pool, sandbox)
    actions = plan(cases, tasks, baseline, router, POLICIES)
    if any(a.external or a.calls not in (1, 2) for a in actions.values()):
        raise ValueError('Non-local action or call limit violation')
    if mixed:
        suffix = '' if dataset == 'pilot' else '_transfer'
        raw = (RECOVERY / f'specialist{suffix}.json').read_bytes()
        mixed_router = MixedRouter(router, json.loads(raw))
        extra = plan(cases, tasks, baseline, mixed_router, MIXED)
    manifest = dict(wasi_sha256=DIGEST, public_sources=router.trace, draft_sources=router.attempts,
                    probes=[dict(request_sha256=p.digest, agree=result, count=len(_probes(p)))
                            for (p, _, _), result in router.agreements.items()])
    (OUT / f'{dataset}_sources.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
    policies = grade(dataset, cases, baseline, tasks, actions, sandbox, POLICIES, OUT)
    report(dataset, policies, actions, OUT)
    contrasts = []
    for name, controls in [('draft_after', ('local_after',)), ('agreement', ('local_after', 'draft_after', 'two_pass'))]:
        contrasts.extend(_paired(dataset, {key: policies[key] for key in (name, *controls)}, name))
    _write_csv(OUT / f'{dataset}_contrasts.csv', contrasts)
    if mixed:
        dest = WEEK / 'results_selective'
        dest.mkdir(parents=True, exist_ok=True)
        variants = grade(dataset, cases, baseline, tasks, extra, sandbox, MIXED, dest)
        report(dataset, variants, extra, dest)
        comparison = _paired(dataset, {**variants, 'agreement': policies['agreement']}, 'specialist_selective')
        for row in comparison:
            for field in row:
                if 'usd' in field:
                    row[field] = None
        _write_csv(dest / f'{dataset}_contrasts.csv', comparison)
        (dest / f'{dataset}_manifest.json').write_text(json.dumps(dict(
            specialist_sha256=sha256(raw).hexdigest(), wasi_sha256=DIGEST), indent=2) + '\n', encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-only', action='store_true')
    parser.add_argument('--with-specialist', action='store_true', help='Also replay frozen external comparisons')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    run_archives(lambda *inputs: evaluate(*inputs, mixed=args.with_specialist), args.pilot_only)


if __name__ == '__main__':
    main()
