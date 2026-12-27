"""Frozen Week 12 experiment inputs. Keep evaluator-only fields out of Request/Draft."""
from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path

from .prompts import extract_code
from .week12_policy import Draft, Request, EXPERT, FAST, PLAIN, THINK
from .week12_replay import ARCHIVE, PUBLIC, ROOT

MAIN = Path('runs/kurnia_modal/main')
SCENARIO = 'api_scale_1x_3x_10x'
TRACE = ARCHIVE / SCENARIO / f'week9_veridart_per_task_{SCENARIO}.csv'
MAIN_TRACE = (Path('runs/week9/kaggle_full_out/out_week9/week10_2433/veridart')
              / SCENARIO / TRACE.name)
HASHES = {
    MAIN_TRACE: '00c48e52ce52d596ee05168f5e346f8fa62b9a2e770d3f665364729617cb7767',
    ROOT / 'tasks.jsonl': '0fd028c066afa5b321ed8651ddb8296182021372fd5186f02dc27a3b47fa9f19',
    ROOT / 'runs.jsonl': 'c41e68f775c59c36f4ca5a5f47fef3a9339fe13e8ffb4878973925d5c0d33778',
    MAIN / 'tasks.jsonl': 'c52267afb73a10042d9346928a676b7c62d388b1dd8e1e191bd2bd303bb72e12',
    MAIN / 'runs.jsonl': '0a51393bec330197d2ca7d76a43dfc07ade499511c219c8709b4fefb23ec0fab',
    TRACE: 'b7765436f6eba18532fd8c632ee5b12c2d8e75698573eaba872e985698f50cd3',
}
TINY = 'qwen3-1.7b'


@dataclass(slots=True)
class Case:
    task_id: str
    group: str
    fold: int
    run_id: int
    task_type: str
    source: str
    request: Request
    drafts: dict[str, Draft]
    truth: dict[str, int]
    api: dict[str, float]
    gpu: dict[str, float]
    latency_ms: dict[str, float] | None = None

    @property
    def prompt(self):
        return self.request.prompt

    @property
    def kind(self):
        return self.request.kind

    @property
    def has_tests(self):
        return self.request.has_tests

    def restricted(self, *, no_list=False, templates=True):
        if no_list and self.source == 'test_list':
            # The archive cannot tell whether only the first assert passed.
            return replace(self, request=Request.parse(self.prompt, False, templates),
                           drafts={m: replace(d, valid=d.compile_ok) for m, d in self.drafts.items()})
        return replace(self, request=Request.parse(self.prompt, self.has_tests, templates))


def group_key(task):
    meta = task['metadata']
    origin = meta.get('group') or task['task_id']
    return f"{meta['library']}/{origin}" if task['dataset'] == 'ds1000' else origin


def _frozen(path):
    raw = path.read_bytes().replace(b'\r\n', b'\n')
    if sha256(raw).hexdigest() != HASHES[path]:
        raise ValueError(f'Week 12 input changed: {path}')
    return raw.decode('utf8').splitlines()


def archived(path=TRACE):
    trace = {r['task_id']: r for r in csv.DictReader(_frozen(path))
             if r['split'] == 'cv' and r['policy'] == 'veridart_pure_g0.02'}
    if path == MAIN_TRACE:
        if len(trace) != 2433:
            raise ValueError('Incomplete historical transfer archive')
        return trace
    if (len(trace) != 200 or round(3 * sum(float(r['pass_rate']) for r in trace.values())) != 458
            or round(5 * sum(float(r['mean_cost']) for r in trace.values()), 6) != 5.409149):
        raise ValueError('Historical API trace does not match the published leaderboard')
    return trace


def public_request(t):
    source = t['metadata']['sample_source']
    return Request.parse(t['description'] + '\n' + t['signature'],
                         source in PUBLIC and bool(t['sample_tests']))


def public_draft(row, code, use_checks):
    syntax = row['compile_ok']
    return Draft(code, syntax and (not use_checks or row['sample_tests_ok']), syntax,
                 row.get('finish_reason') == 'length' or row['output_tokens'] >= row['max_tokens'],
                 row['prompt_tokens'], row['output_tokens'], row['reasoning_tokens'])


def load_cases(root, trace, excluded=frozenset()):
    pilot = root == ROOT
    repeats = 3 if pilot else 5
    tasks = {t['task_id']: t for t in map(json.loads, _frozen(root / 'tasks.jsonl'))}
    groups = {tid: group_key(t) for tid, t in tasks.items()}
    requests = {tid: public_request(t) for tid, t in tasks.items() if groups[tid] not in excluded}
    folds = {tid: int(trace[tid]['fold']) if pilot else int(sha256(groups[tid].encode()).hexdigest(), 16) % 5
             for tid in requests}
    if len({(groups[t], folds[t]) for t in requests}) != len({groups[t] for t in requests}):
        raise ValueError('One source problem crosses fold boundaries')
    if pilot and set(trace) != requests.keys():
        raise ValueError('Historical task IDs do not match the pilot')
    cases = {(tid, i): Case(tid, groups[tid], folds[tid], i, tasks[tid]['task_type'],
                            tasks[tid]['metadata']['sample_source'], req, {}, {}, {}, {}, {})
             for tid, req in requests.items() for i in range(repeats)}
    digest = sha256()
    for row in map(json.loads, _frozen(root / 'runs.jsonl')):
        tid, rid, model = row['task_id'], row['run_id'], row['model_id']
        if groups[tid] in excluded:
            continue
        c = cases[tid, rid]
        if model in c.drafts or not isinstance(row['full_tests_ok'], bool):
            raise ValueError(f'Invalid verdict: {tid}/{rid}/{model}')
        path = Path(row['raw_output_path'].replace('\\', '/'))
        if '..' in path.parts or not path.is_relative_to(root / 'raw'):
            raise ValueError(f'Unexpected raw path: {path}')
        raw = path.read_bytes().replace(b'\r\n', b'\n')
        digest.update(sha256(raw).digest())
        code = extract_code(raw.decode('utf8', errors='replace'))
        use_checks = c.has_tests or c.source == 'format_only'
        d = public_draft(row, code, use_checks)
        c.drafts[model] = d
        c.truth[model] = int(row['full_tests_ok'])
        rate = 0.50 if model.startswith(PLAIN) else 0.15 if model.startswith(FAST) else 0.05
        c.api[model] = rate * (d.prompt_tokens + 3 * d.output_tokens) / 1e6
        c.gpu[model] = row['cost_usd']
        if row.get('total_latency_ms') is not None:
            c.latency_ms[model] = row['total_latency_ms']
    expected = {FAST, PLAIN, TINY}
    if pilot:
        expected.update((THINK, EXPERT, 'qwen3-4b-original', TINY + '-think'))
    if (len(requests) != (200 if pilot else 2095) or any(c.drafts.keys() != expected for c in cases.values())
            or len({c.group for c in cases.values()}) != (199 if pilot else 1479)):
        raise ValueError('Wrong experiment dimensions or model coverage')
    return list(cases.values()), digest.hexdigest()
