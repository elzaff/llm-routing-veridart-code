"""Unseen Week 15 grid. Freeze locally, then run on the shared MCI machine.

No API. One process per mode; each exits before the next mode or Docker scoring.
Create runs/week15/PAUSE to release the GPU. Rerunning resumes completed cells.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .prompts import extract_code, render_prompt
from .schema import Task
from .week11_weights import MODELS, fetch_revision
from .week15_holdout import tasks

ROOT = Path('runs/week15')
OUT = Path('weeks/week15_pure_routing/results')
PROFILES = {'pure': 'router.json', 'review': 'review/router.json', 'general': 'general/router.json'}
CHECKPOINTS = {
    'qwen3-1.7b': MODELS['qwen3-1.7b-think'],
    'qwen3-4b': ('Qwen/Qwen3-4B-Instruct-2507', 'cdbee75f17c01a7cc42f958dc650907174af0554'),
    'qwen3-4b-original': MODELS['qwen3-4b-original-think'],
    'qwen3-8b': MODELS['qwen3-8b-think'],
}
MODES = {m: base for base in CHECKPOINTS for m in (base, base+'-think') if m == base or m in MODELS}
EXPERT = 'qwen3-8b-think'
SOURCES = ('__init__ schema prompts execution week11 week11_decode week11_grade week11_weights '
           'week12_contract week12_data week12_literal week12_policy week12_replay week13_verify '
           'week15_examples week15_general week15_grid week15_holdout week15_policy week15_review week15_verify').split()


def _digest(payload):
    return sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def manifest(sample):
    paths = [Path('pipeline') / (name + '.py') for name in SOURCES] + [OUT / p for p in PROFILES.values()]
    return dict(primary='review', comparator=EXPERT, secondary=['pure', 'general'], seed=42,
                tasks=_digest([t.to_dict() for t in sample]), modes=list(MODES),
                inputs={p.as_posix(): sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in paths},
                checkpoints={k: list(v) for k,v in CHECKPOINTS.items()},
                categories=dict(Counter(t.task_type for t in sample)), repeats=1,
                protocol='authored Python screening, 50 paired tasks, single draw, no training')


def freeze(sample):
    from .week12_data import MAIN, ROOT as PILOT, group_key
    from .week15_fresh import SPLITS

    def normalize(s):
        return ''.join(s.casefold().split())

    prompts = {normalize(t.prompt) for split in SPLITS.values() for t in split}
    groups = {t.group for split in SPLITS.values() for t in split}
    for folder in (MAIN, PILOT):
        with (folder/'tasks.jsonl').open(encoding='utf8') as f:
            for line in f:
                row = json.loads(line)
                groups.add(group_key(row))
                prompts.update(normalize(x) for x in (row['description'], render_prompt(Task.from_dict(row))))
    for t in sample:
        if t.task_id in groups or any(normalize(x) in prompts for x in (t.description, render_prompt(t))):
            raise ValueError(f'Overlap: {t.task_id}')
        groups.add(t.task_id)
        prompts.add(normalize(t.description))
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/'manifest.json').open('x', encoding='utf8') as f:
        json.dump(manifest(sample), f, indent=2)
    print('Frozen: 50 unique groups, no exact normalized prompt collisions with pilot/main/SmolLM2')


def profiles():
    from .week15_general import GeneralRouter
    from .week15_policy import Router
    routers = {k: (GeneralRouter if k == 'general' else Router).load(OUT/p) for k,p in PROFILES.items()}
    if any(set(r.modes) != MODES.keys() for r in routers.values()):
        raise ValueError('Profile and inference menus differ')
    return routers


def _path(mode, index):
    return ROOT/'raw'/mode/f'{index:02}.json'


def _meta(mode, t, index, run):
    return dict(task_id=t.task_id, model=mode, revision=CHECKPOINTS[MODES[mode]][1],
                seed=42+index, max_tokens=16384 if mode.endswith('-think') else 8192, run=run)


def _load(path, meta):
    row = json.loads(path.read_text('utf8'))
    if any(row[k] != v for k,v in meta.items()) or not isinstance(row['answer'], str):
        raise ValueError(f'Wrong checkpoint: {path}')
    if not 0 < row['output_tokens'] <= meta['max_tokens'] or row['finish_reason'] not in ('length','stop'):
        raise ValueError(f'Bad decode: {path}')
    return row


def status(state, **fields):
    from .week11 import atomic
    event = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), state=state, **fields)
    print(json.dumps(event), flush=True)
    atomic(ROOT/'status.json', event)


def worker(device, sample, mode, run, smoke=False):
    from .week11 import PAUSED, atomic, pressure
    from .week11_decode import Decoder
    import torch

    def guard(reserved):
        reason = pressure(device, reserved, root=ROOT)
        if reason:
            status('yielding', mode=mode, reason=reason)
            raise SystemExit(PAUSED)

    guard(None)
    status('loading', mode=mode)
    decoder = Decoder(ROOT/'weights'/CHECKPOINTS[MODES[mode]][1], thinking=mode.endswith('-think'))
    guard(torch.cuda.memory_reserved())
    decoder.check(sample[0])
    if smoke:
        row, = decoder.generate(sample[0], 42, guard, lambda *_: None, caps=(32,))
        if not mode.endswith('-think') and (not row['answer'] or row['reasoning_tokens']):
            raise RuntimeError('Missing direct answer')
        print(mode, row['output_tokens'], row['reasoning_tokens'], 'greedy parity OK')
        return
    for i, t in enumerate(sample):
        path = _path(mode, i)
        if path.exists():
            continue
        guard(torch.cuda.memory_reserved())
        meta = _meta(mode, t, i, run)

        def pulse(tokens, elapsed):
            status('decoding', mode=mode, index=i, tokens=tokens, wall=round(elapsed, 2))

        pulse(0, 0)
        row, = decoder.generate(t, meta['seed'], guard, pulse, caps=(meta['max_tokens'],))
        atomic(path, dict(row, **meta))
        status('decoded', mode=mode, index=i, tokens=row['output_tokens'], peak_mib=row['peak_vram_mib'])


def grade_mode(mode, sample, run):
    from .execution import compile_candidate
    from .week11 import atomic
    from .week11_grade import grade
    for i, t in enumerate(sample):
        path = _path(mode, i)
        row = _load(path, _meta(mode, t, i, run))
        if 'full_tests_ok' in row:
            continue
        # Never give the public verifier any hidden tests or expected answers.
        answer = row['answer']
        syntax, _ = compile_candidate(extract_code(answer))
        public = syntax and (not t.sample_tests or grade(replace(t, tests=t.sample_tests, sample_tests=[]), answer))
        hidden = syntax and grade(replace(t, sample_tests=[]), answer)
        row.update(compile_ok=syntax, sample_tests_ok=public, full_tests_ok=hidden)
        atomic(path, row)
        status('graded', mode=mode, index=i)


def summarize(sample, run):
    import numpy as np
    from .week12_data import public_request, public_draft
    routers = profiles()
    results = []
    for i, t in enumerate(sample):
        req = public_request(t.to_dict())
        rows = {m:_load(_path(m,i), _meta(m,t,i,run)) for m in MODES}
        if any(type(row[k]) is not bool for row in rows.values() for k in ('compile_ok','sample_tests_ok','full_tests_ok')):
            raise ValueError('Missing grade')
        truth = {m:int(r['full_tests_ok']) for m,r in rows.items()}
        outputs = {}
        for name, router in routers.items():
            calls = []

            def get(m):
                if m in calls or len(calls) >= 2:
                    raise ValueError('Invalid purchase')
                calls.append(m)
                return public_draft(rows[m], extract_code(rows[m]['answer']), True)

            d = router.route(req, get)
            if calls != [m for m in (d.first,d.second) if m] or d.returned not in calls:
                raise ValueError('Unpaid answer')
            outputs[name] = dict(calls=calls, returned=d.returned, passed=truth[d.returned],
                                 first_passed=truth[d.first], reason=d.reason,
                                 tokens=sum(rows[m]['output_tokens'] for m in calls))
        results.append(dict(task=t.task_id, kind=t.task_type, truth=truth, oracle=max(truth.values()), profiles=outputs))
    report = dict(run=run, n=len(results), oracle=sum(r['oracle'] for r in results),
                  singles={m:sum(r['truth'][m] for r in results) for m in MODES}, profiles={})
    # Paired bootstrap, retaining the fixed ten-per-category mix in every replicate.
    indices = np.array([[i for i,t in enumerate(sample) if t.task_type == k] for k in sorted({t.task_type for t in sample})])
    draws = np.random.default_rng(42).integers(0, indices.shape[1], (5000, *indices.shape))
    boot = indices[np.arange(len(indices))[:,None], draws]
    for name in routers:
        scores = [r['profiles'][name] for r in results]
        delta = np.array([s['passed']-r['truth'][EXPERT] for s,r in zip(scores,results,strict=True)])
        report['profiles'][name] = dict(passed=sum(s['passed'] for s in scores), calls=sum(len(s['calls']) for s in scores),
            first_passed=sum(s['first_passed'] for s in scores), wins=int((delta>0).sum()), losses=int((delta<0).sum()),
            by_kind={k:sum(r['profiles'][name]['passed'] for r in results if r['kind']==k) for k in sorted({t.task_type for t in sample})},
            delta_pp=float(delta.mean()*100), paired_ci95_pp=np.percentile(delta[boot].mean(axis=(1,2))*100,[2.5,97.5]).tolist())
    return dict(summary=report, decisions=results)


def supervise(device, sample, run):
    from .week11 import atomic, pressure, PAUSED
    for base,(repo,revision) in CHECKPOINTS.items():
        prepared = False
        for mode, owner in MODES.items():
            if owner != base:
                continue
            _path(mode,0).parent.mkdir(exist_ok=True, parents=True)
            if not all(_path(mode,i).exists() for i in range(len(sample))):
                if not prepared:
                    status('preparing', mode=mode)
                    fetch_revision(ROOT, repo, revision)
                    prepared = True
                while True:
                    reason = pressure(device, root=ROOT)
                    if reason:
                        status('paused', reason=reason, mode=mode)
                    else:
                        child = subprocess.run([sys.executable, '-B', '-u', '-m', 'pipeline.week15_grid', '--worker', mode])
                        if child.returncode != PAUSED:
                            child.check_returncode()
                            break
                    time.sleep(60)
            grade_mode(mode, sample, run)
            status('validated', mode=mode, n=len(sample))
        folder = ROOT/'weights'/revision
        if folder.is_dir():
            shutil.rmtree(folder)  # Only this grid's private staging copy.
    result = summarize(sample,run)
    atomic(ROOT/'report.json',result)
    status('complete', **result['summary'])


def main():
    sample = tasks()
    args = sys.argv[1:]
    if args == ['--freeze']:
        freeze(sample)
        return
    frozen = json.loads((ROOT/'manifest.json').read_text('utf8'))
    if manifest(sample) != frozen:
        raise ValueError('Inputs changed after freeze')
    run = _digest(frozen)
    if args == ['--report']:
        print(json.dumps(summarize(sample,run)['summary'], indent=2))
        return
    import msvcrt
    import psutil
    import pynvml as nv
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):
        os.environ[key] = '2'
    os.environ.update(HF_HOME=str((ROOT/'hf').resolve()), HF_HUB_OFFLINE='1', TEMP=str(Path('tmp').resolve()),
                      TMP=str(Path('tmp').resolve()), TOKENIZERS_PARALLELISM='false', PYTHONUTF8='1')
    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(0)
    if '5090' not in nv.nvmlDeviceGetName(device):
        raise RuntimeError('Expected MCI RTX 5090')
    if len(args)==2 and args[0]=='--worker':
        worker(device,sample,args[1],run)
        return
    with (ROOT/'run.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if len(args)==2 and args[0]=='--smoke':
            worker(device,sample,args[1],run,smoke=True)
        elif args == ['--preflight']:
            from .week11_grade import grade
            from .week13_verify import _monty_pool
            if _monty_pool() is None or len(profiles()) != 3:
                raise RuntimeError('Missing verifier or profiles')
            for t in sample:
                if not grade(replace(t,tests=t.sample_tests+t.tests,sample_tests=[]),t.reference_solution):
                    raise RuntimeError(f'Invalid reference: {t.task_id}')
            if grade(sample[0], 'class Solution:\n    def calm_span(self,a,k): return 0'):
                raise RuntimeError('Negative control passed')
            print('50 sandbox references + negative control OK, Monty and profiles loaded', run)
        elif not args:
            supervise(device,sample,run)
        else:
            raise SystemExit('Expected --freeze, --preflight, --smoke MODE, --report or no arguments')


if __name__ == '__main__':
    main()
