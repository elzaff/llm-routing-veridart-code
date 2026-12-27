"""Selective P2: replay the pilot first call, then compare two fresh CPU calls."""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
from textwrap import indent
from time import perf_counter

from pydantic_monty import Monty, MontyRuntimeError, MontySyntaxError

from .prompts import extract_code
from .week12_data import HASHES, _frozen, public_request
from .week12_policy import ORIGINAL
from .week12_replay import ROOT

OUT = Path('weeks/week13_adaptive_routing/results')
MODEL_URL = ('https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/'
             '7be6f65f1db715fe5dc5a4634c0d459b4eed42ec/SmolLM2-360M-Instruct-Q4_K_M.gguf')
MODEL_HASH = '2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2'
MODEL_BYTES = 270_590_880
DRAW, SIZE, CAP, THREADS, SEED = 0, 8, 192, 2, 13
LIMITS = {'max_memory': 2_000_000, 'max_recursion_depth': 40, 'max_feed_duration_secs': 0.25}
BRANCHES = ('feedback_repair', 'independent_regeneration')


@dataclass(frozen=True)
class PublicTask:
    entry: str
    request: str
    checks: str


def check_source(scripts, entry):
    """Accept the frozen HumanEvalFix check(candidate) script form, not arbitrary harnesses."""
    if len(scripts) != 1:
        raise ValueError('not a single check script')
    wrapper, *calls = ast.parse(scripts[0]).body
    if (not isinstance(wrapper, ast.FunctionDef) or wrapper.name != 'check'
            or wrapper.decorator_list or len(wrapper.args.args) != 1
            or wrapper.args.defaults or wrapper.args.posonlyargs or wrapper.args.kwonlyargs
            or wrapper.args.vararg or wrapper.args.kwarg
            or not all(isinstance(node, ast.Assert) for node in wrapper.body)
            or not calls):
        raise ValueError('unsupported check body')
    for stmt in calls:
        if (not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call)
                or not isinstance(stmt.value.func, ast.Name) or stmt.value.func.id != 'check'
                or stmt.value.keywords or len(stmt.value.args) != 1
                or not isinstance(stmt.value.args[0], ast.Name) or stmt.value.args[0].id != entry):
            raise ValueError('unsupported check invocation')
    return scripts[0]


def cohort(tasks):
    excluded, eligible = {}, {}
    for task in tasks:
        tid = task['task_id']
        if task['dataset'] != 'humanevalfix':
            excluded[tid] = 'outside HumanEvalFix scope'
            continue
        request = public_request(task)
        if not request.has_tests or task['metadata']['sample_source'] != 'example_test':
            excluded[tid] = 'no supported public examples'
            continue
        try:
            checks = check_source(task['sample_tests'], task['entry_point'])
        except (SyntaxError, ValueError):
            excluded[tid] = 'unsupported public check schema'
            continue
        eligible[tid] = PublicTask(task['entry_point'], request.prompt, checks)
    order = sorted(eligible, key=lambda tid: (sha256(tid.encode()).digest(), tid))
    excluded.update(dict.fromkeys(order[SIZE:], 'eligible, outside fixed hash slice'))
    return {tid: eligible[tid] for tid in order[:SIZE]}, excluded


def score(pool, code, entry, checks):
    """Keep candidate globals away from trusted checks; never execute on the host."""
    try:
        tree = ast.parse(code)
        if not any(isinstance(n, ast.FunctionDef) and n.name == entry for n in tree.body):
            return 'missing function'
        if (any(not isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom,
                                   ast.Assign, ast.AnnAssign, ast.Expr)) for n in tree.body)
                or any(isinstance(n, ast.Global) for n in ast.walk(tree))):
            return 'unsupported candidate module'
        program = (f'def __week13_candidate():\n{indent(ast.unparse(tree), "    ")}\n'
                   f'    return {entry}\n{entry} = __week13_candidate()\n{checks}')
        with pool.checkout(limits=LIMITS) as session:
            session.feed_run(program, inputs={})
    except (SyntaxError, ValueError, RecursionError, MontySyntaxError):
        return 'syntax error'
    except MontyRuntimeError as exc:
        # Only expose a bounded public error class; never include candidate-controlled text.
        kind = re.match(r'[A-Za-z]+(?:Error|Exception)\b', str(exc))
        return kind[0] if kind else 'runtime error'
    return 'pass'


def second_prompts(task, first, public_status):
    if public_status == 'pass':
        return {}
    base = (f'{task.request}\n\nPublic checks:\n{task.checks}\n\n'
            f'Return only complete Python source defining `{task.entry}`.')
    repair = (f'{base}\n\nAn initial draft failed the public checks ({public_status}). '
              f'Correct this draft:\n```python\n{first}\n```')
    return dict(zip(BRANCHES, (repair, base), strict=True))


def choose_recovery(pool, task, first, public_status):
    """Use partial success as repair evidence; never inspect either second draft."""
    if public_status == 'pass':
        return 'first_only'
    if public_status == 'AssertionError':
        wrapper, *calls = ast.parse(task.checks).body
        for assertion in wrapper.body:
            single = ast.FunctionDef(name=wrapper.name, args=wrapper.args, body=[assertion],
                                     decorator_list=[], lineno=wrapper.lineno)
            check = ast.unparse(ast.Module(body=[single, *calls], type_ignores=[]))
            if score(pool, first, task.entry, check) == 'pass':
                return 'feedback_repair'
    return 'independent_regeneration'


def _generate(model, prompt):
    start = perf_counter()
    result = model.create_chat_completion(messages=[{'role': 'user', 'content': prompt}],
                                          max_tokens=CAP, temperature=0, seed=SEED)
    choice, = result['choices']
    text = choice['message']['content'] or ''
    return {'prompt': prompt, 'output': text, 'code': extract_code(text),
            'usage': result['usage'], 'finish_reason': choice['finish_reason'],
            'wall_seconds': round(perf_counter() - start, 4)}


def _summary(rows):
    def extra(row, name):
        return row['second'].get(row['action'] if name == 'adaptive' else name, {})

    return {
        name: {
            'n': len(rows),
            'public_pass': sum(row['policies'][name]['public'] == 'pass' for row in rows),
            'private_pass': sum(row['policies'][name]['private'] == 'pass' for row in rows),
            'private_unscored': sum(row['policies'][name]['private'] == 'unsupported contract'
                                    for row in rows),
            'calls': sum(row['policies'][name]['calls'] for row in rows),
            'second_prompt_tokens': sum(extra(row, name).get('usage', {}).get('prompt_tokens', 0) for row in rows),
            'second_completion_tokens': sum(extra(row, name).get('usage', {}).get('completion_tokens', 0)
                                            for row in rows),
            'second_wall_seconds': round(sum(extra(row, name).get('wall_seconds', 0) for row in rows), 4),
        }
        for name in ('first_only', *BRANCHES, 'adaptive')
    }


def run(model):
    tasks = {t['task_id']: t for t in map(json.loads, _frozen(ROOT / 'tasks.jsonl'))}
    selected, excluded = cohort(tasks.values())
    drafts = {r['task_id']: r for r in map(json.loads, _frozen(ROOT / 'runs.jsonl'))
              if r['task_id'] in selected and r['run_id'] == DRAW and r['model_id'] == ORIGINAL}
    rows = []
    with Monty(max_processes=1) as pool:
        for index, (tid, task) in enumerate(selected.items()):
            draft = drafts[tid]
            path = Path(draft['raw_output_path'].replace('\\', '/'))
            if '..' in path.parts or not path.is_relative_to(ROOT / 'raw'):
                raise ValueError(f'Invalid raw path: {path}')
            raw = path.read_bytes().replace(b'\r\n', b'\n')
            first = extract_code(raw.decode('utf8'))
            public_status = score(pool, first, task.entry, task.checks)
            action = choose_recovery(pool, task, first, public_status)
            prompts = second_prompts(task, first, public_status)
            # Alternate execution order. Each call gets only its own prompt, no history.
            second = {name: _generate(model, prompts[name])
                      for name in (BRANCHES if index % 2 == 0 else BRANCHES[::-1]) if name in prompts}
            rows.append({'task_id': tid, 'task': asdict(task), 'triggered': bool(prompts),
                         'first': {'code': first, 'raw_sha256': sha256(raw).hexdigest(),
                                   'run_id': DRAW, 'model_id': ORIGINAL, 'public': public_status,
                                   'archive_public_pass': draft['sample_tests_ok'],
                                   **{key: draft[key] for key in ('max_tokens', 'prompt_tokens', 'output_tokens')}},
                         'action': action, 'second': second})
            print(tid, public_status, 'second calls', len(second), flush=True)

        # Only this offline evaluator uses the private contracts. No results can change a decision.
        for row in rows:
            tid = row['task_id']
            task = selected[tid]
            try:
                private = check_source(tasks[tid]['tests'], task.entry)
            except (SyntaxError, ValueError):
                private = None
            first = row['first']
            outcome = {'public': first['public'], 'calls': 1,
                       'private': score(pool, first['code'], task.entry, private) if private
                       else 'unsupported contract'}
            row['policies'] = {'first_only': outcome}
            for name in BRANCHES:
                if name not in row['second']:
                    row['policies'][name] = outcome
                    continue
                code = row['second'][name]['code']
                row['policies'][name] = {
                    'public': score(pool, code, task.entry, task.checks), 'calls': 2,
                    'private': score(pool, code, task.entry, private) if private else 'unsupported contract',
                }
            row['policies']['adaptive'] = row['policies'][row['action']]
    return rows, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='Pinned SmolLM2 GGUF downloaded locally')
    args = parser.parse_args()
    if args.model.stat().st_size != MODEL_BYTES:
        parser.error('unexpected GGUF size')
    with args.model.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    if digest != MODEL_HASH:
        parser.error('unexpected GGUF digest')
    from llama_cpp import Llama

    start = perf_counter()
    model = Llama(model_path=str(args.model), n_ctx=2048, n_threads=THREADS, n_threads_batch=THREADS,
                  n_gpu_layers=0, seed=SEED, chat_format='chatml', verbose=False)
    try:
        rows, excluded = run(model)
    finally:
        model.close()
    triggered = [row for row in rows if row['triggered']]
    assert len(rows) == SIZE, 'incomplete fixed slice'
    report = {
        'scope': 'new CPU completions on a fixed HumanEvalFix pilot slice; not a new pilot or transfer run',
        'selection': 'smallest SHA-256(task_id), 8 of eligible public HumanEvalFix contracts; pilot draw 0',
        'model': {'first': ORIGINAL, 'second': 'SmolLM2-360M-Instruct Q4_K_M', 'url': MODEL_URL,
                  'sha256': digest, 'bytes': MODEL_BYTES, 'threads': THREADS, 'max_new_tokens': CAP,
                  'seed': SEED, 'temperature': 0, 'backend': version('llama-cpp-python')},
        'sandbox': {'version': version('pydantic_monty'), 'limits': LIMITS},
        'frozen_inputs': {p.as_posix(): HASHES[p] for p in (ROOT / 'tasks.jsonl', ROOT / 'runs.jsonl')},
        'cohort': [row['task_id'] for row in rows], 'triggered': [row['task_id'] for row in triggered],
        'excluded': excluded,
        'full_slice': _summary(rows), 'triggered_only': _summary(triggered),
        'wall_seconds': round(perf_counter() - start, 4),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'repair_summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    (OUT / 'repair_cases.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf8')
    print(json.dumps({k: report[k] for k in ('full_slice', 'triggered_only', 'wall_seconds')}, indent=2))


if __name__ == '__main__':
    main()
