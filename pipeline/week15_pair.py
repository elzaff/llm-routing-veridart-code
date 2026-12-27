"""Prospective paired comparison. Run in a fresh directory, not the 50-task grid.

The fixed 8B arm and Cascade share the exact same completion whenever Cascade
buys 8B. Only missing purchases are generated. Seal choices before grading.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from hashlib import sha256
from math import comb
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .prompts import extract_code, render_prompt
from .schema import TASK_TYPES, Task
from .week11_weights import fetch_revision
from .week12_data import public_draft, public_request
from .week12_policy import EXPERT, FAST, PLAIN, THINK
from .week15_cascade import Cascade
from .week15_grid import CHECKPOINTS, MODES, OUT, ROOT, SOURCES, _digest, _load, _meta, _path, status

MANIFEST = OUT / 'pair100_manifest.json'
SAMPLE = ROOT / 'pair100.jsonl'
# Both 8B modes share a checkpoint. 4B Thinking may call 8B Thinking (cached)
# or request a direct rescue. No third purchase is allowed.
ORDER = (EXPERT, PLAIN, THINK, FAST)
POLICY = 'c11024a4c3c997aec6f84037c97ab5b7aa9f6a1154aa7b2a615df70dc34b0bf2'


def _inputs():
    paths = [Path('pipeline') / (s+'.py') for s in [*SOURCES, 'week15_cascade', 'week15_pair']]
    return {p.as_posix(): sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in paths}


def freeze():
    from . import (week15_pair_algo, week15_pair_data, week15_pair_functions,
                   week15_pair_reason, week15_pair_repairs)
    from .week12_data import ROOT as PILOT, MAIN, group_key
    from .week15_fresh import SPLITS
    from .week15_holdout import tasks

    inputs = _inputs()
    if inputs['pipeline/week15_cascade.py'] != POLICY:
        raise ValueError('Cascade changed since validation was requested')
    previous = json.loads((OUT/'holdout_manifest.json').read_text('utf8'))['inputs']
    if any(inputs[k] != v for k,v in previous.items() if k.startswith('pipeline/')):
        raise ValueError('Historical inference or grading code changed')
    modules = (week15_pair_algo, week15_pair_functions, week15_pair_repairs, week15_pair_data, week15_pair_reason)
    sample = [replace(t, dataset='pair100', task_id='pair100/'+t.task_id.split('/')[-1])
              for module in modules for t in module.tasks()]
    if Counter(t.task_type for t in sample) != dict.fromkeys(TASK_TYPES, 20):
        raise ValueError('Expected 20 per category')

    def norm(s):
        return ''.join(s.casefold().split())

    groups = {t.group for split in SPLITS.values() for t in split}
    prompts = {norm(t.prompt) for split in SPLITS.values() for t in split}
    old = tasks()
    for folder in (PILOT, MAIN):
        with (folder/'tasks.jsonl').open(encoding='utf8') as f:
            for row in map(json.loads, f):
                groups.add(group_key(row))
                prompts.update((norm(row['description']), norm(render_prompt(Task.from_dict(row)))))
    for t in old:
        groups.add(t.task_id)
        prompts.update((norm(t.description), norm(render_prompt(t))))
    names = {t.task_id.split('/')[-1] for t in old}
    for t in sample:
        name = t.task_id.split('/')[-1]
        texts = {norm(t.description), norm(render_prompt(t))}
        if name in names or t.task_id in groups or texts & prompts or not t.tests or not t.reference_solution:
            raise ValueError(f'Collision or missing reference: {t.task_id}')
        names.add(name)
        prompts.update(texts)
    frozen = dict(study='pair100', primary='Cascade minus fixed Qwen3-8B Thinking, full tests',
                  repeats=1, seed='42 + task index', inputs=inputs, tasks=_digest([t.to_dict() for t in sample]),
                  categories=dict(Counter(t.task_type for t in sample)), modes=list(ORDER),
                  comparison='paired two-sided exact McNemar; stratified paired bootstrap 5000 seed 42',
                  sources={m.__name__:sha256(Path(m.__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                           for m in modules})
    ROOT.mkdir(exist_ok=True, parents=True)
    with SAMPLE.open('x', encoding='utf8') as f:
        for task in sample:
            print(json.dumps(task.to_dict()), file=f)
    with MANIFEST.open('x', encoding='utf8') as f:
        json.dump(frozen, f, indent=2)
    print(_digest(frozen), frozen['categories'])


def load():
    frozen = json.loads(MANIFEST.read_text('utf8'))
    rows = [json.loads(line) for line in SAMPLE.read_text('utf8').splitlines()]
    if (frozen['study'] != 'pair100' or frozen['inputs'] != _inputs() or frozen['tasks'] != _digest(rows)
            or frozen['inputs']['pipeline/week15_cascade.py'] != POLICY or len(rows) != 100):
        raise ValueError('Validation inputs changed after freeze')
    return [Task.from_dict(r) for r in rows], _digest(frozen)


class _Need(Exception):
    pass


def choose(t, drafts):
    """Resolve the next purchase or final choice without access to private verdicts."""
    calls = []

    def get(mode):
        if len(calls) == 2 or mode in calls or mode not in ORDER:
            raise ValueError('Unsupported purchase')
        calls.append(mode)
        if mode not in drafts:
            raise _Need(mode)
        return drafts[mode]

    try:
        d = Cascade().route(public_request(t.to_dict()), get)
    except _Need as missing:
        return missing.args[0], None
    if d.returned not in calls or calls != [m for m in (d.first,d.second) if m]:
        raise ValueError('Invalid decision')
    return None, dict(task_id=t.task_id, kind=t.task_type, calls=calls, returned=d.returned, reason=d.reason)


def _row(mode, i, t, run):
    return _load(_path(mode,i), _meta(mode,t,i,run))


def worker(device, sample, run, mode, indices):
    from .week11 import PAUSED, atomic, pressure
    from .week11_decode import Decoder
    import torch

    def guard(reserved):
        reason = pressure(device, reserved, root=ROOT)
        if reason:
            status('yielding', mode=mode, reason=reason)
            raise SystemExit(PAUSED)

    guard(None)
    status('loading', mode=mode, scheduled=len(indices))
    decoder = Decoder(ROOT/'weights'/CHECKPOINTS[MODES[mode]][1], thinking=mode.endswith('-think'))
    guard(torch.cuda.memory_reserved())
    decoder.check(sample[indices[0]])
    for n,i in enumerate(indices):
        if _path(mode,i).exists():
            continue
        guard(torch.cuda.memory_reserved())
        t = sample[i]
        meta = _meta(mode,t,i,run)

        def pulse(tokens, seconds):
            status('decoding', mode=mode, index=i, completed=n, scheduled=len(indices),
                   tokens=tokens, wall=round(seconds,2))

        pulse(0,0)
        row, = decoder.generate(t, meta['seed'], guard, pulse, caps=(meta['max_tokens'],))
        atomic(_path(mode,i), dict(row, **meta))
        status('decoded', mode=mode, index=i, completed=n+1, scheduled=len(indices),
               tokens=row['output_tokens'], peak_mib=row['peak_vram_mib'])


def generate(device, mode, indices):
    from .week11 import PAUSED, pressure
    _path(mode,0).parent.mkdir(parents=True,exist_ok=True)
    if all(_path(mode,i).exists() for i in indices):
        return
    status('preparing', mode=mode, scheduled=len(indices))
    fetch_revision(ROOT, *CHECKPOINTS[MODES[mode]])
    while True:
        reason = pressure(device, root=ROOT)
        if reason:
            status('paused', mode=mode, reason=reason)
        else:
            child = subprocess.run([sys.executable, '-B', '-u', '-m', 'pipeline.week15_pair',
                                    '--worker', mode, ','.join(map(str,indices))])
            if child.returncode != PAUSED:
                child.check_returncode()
                return
        time.sleep(60)


def _public(t, i, mode, run):
    from .execution import compile_candidate
    from .week11 import atomic
    from .week11_grade import grade
    r = _row(mode,i,t,run)
    code = extract_code(r['answer'])
    if 'sample_tests_ok' not in r:
        syntax, _ = compile_candidate(code)
        checks = syntax and (not t.sample_tests or grade(replace(t,tests=t.sample_tests,sample_tests=[]), r['answer']))
        r.update(compile_ok=syntax, sample_tests_ok=checks)
        atomic(_path(mode,i), r)
    return public_draft(r,code,True)


def route_all(sample, run, device):
    drafts = [{} for _ in sample]
    choices = [None]*len(sample)
    for stage,mode in enumerate(ORDER):
        indices = [i for i,t in enumerate(sample) if mode == EXPERT or
                   (choices[i] is None and choose(t,drafts[i])[0] == mode)]
        if indices:
            generate(device,mode,indices)
            for n,i in enumerate(indices):
                t = sample[i]
                drafts[i][mode] = _public(t,i,mode,run)
                need, choice = choose(t,drafts[i])
                if need in ORDER[:stage+1]:
                    raise ValueError('Unexpected routing cycle')
                choices[i] = choice
                status('public_checked',mode=mode,completed=n+1,scheduled=len(indices))
        if not any(MODES[m] == MODES[mode] for m in ORDER[stage+1:]):
            folder = ROOT/'weights'/CHECKPOINTS[MODES[mode]][1]
            if folder.is_dir():
                shutil.rmtree(folder)  # This comparison's private checkpoint only.
    if not all(choices):
        raise ValueError('Incomplete decisions')
    return choices


def summarize(rows):
    import numpy as np
    if len({r['task_id'] for r in rows}) != 100 or Counter(r['kind'] for r in rows) != dict.fromkeys(TASK_TYPES,20):
        raise ValueError('Incomplete comparison')
    delta = np.array([[int(r['passed']) - int(r['expert']) for r in rows if r['kind']==k] for k in TASK_TYPES])
    wins, losses = int((delta>0).sum()), int((delta<0).sum())
    discordant = wins+losses
    p = min(1., 2*sum(comb(discordant,j) for j in range(min(wins,losses)+1))/2**discordant)
    draws = np.random.default_rng(42).integers(0,20,(5000,5,20))
    boot = delta[np.arange(5)[:,None],draws].sum(axis=(1,2))
    return dict(n=100, cascade=sum(r['passed'] for r in rows), expert=sum(r['expert'] for r in rows),
                wins=wins, losses=losses, delta_pp=wins-losses, exact_p=p,
                paired_ci95_pp=np.percentile(boot,[2.5,97.5]).tolist(),
                first_passed=sum(r['first_passed'] for r in rows), calls=sum(len(r['calls']) for r in rows),
                generations=sum(len(set(r['calls'])|{EXPERT}) for r in rows),
                cascade_output_tokens=sum(r['tokens'] for r in rows), expert_output_tokens=sum(r['expert_tokens'] for r in rows),
                by_kind={k:{col:sum(r[col] for r in rows if r['kind']==k) for col in ('passed','expert')} for k in TASK_TYPES})


def finish(sample,run,choices):
    from .week11 import atomic
    from .week11_grade import grade
    rows = []
    for i,(t,d) in enumerate(zip(sample,choices,strict=True)):
        if d['task_id'] != t.task_id or d['returned'] not in d['calls'] or not 1<=len(set(d['calls']))==len(d['calls'])<=2:
            raise ValueError('Invalid sealed decision')
        results = {}
        for m in dict.fromkeys([EXPERT,*d['calls']]):
            r = _row(m,i,t,run)
            if 'full_tests_ok' not in r:
                r['full_tests_ok'] = grade(replace(t,sample_tests=[]),r['answer'])
                atomic(_path(m,i),r)
            if type(r['full_tests_ok']) is not bool:
                raise ValueError('Missing private grade')
            results[m] = r
        rows.append(dict(d, passed=results[d['returned']]['full_tests_ok'], expert=results[EXPERT]['full_tests_ok'],
                         first_passed=results[d['calls'][0]]['full_tests_ok'],
                         tokens=sum(results[m]['output_tokens'] for m in d['calls']),expert_tokens=results[EXPERT]['output_tokens']))
        status('graded',completed=i+1,scheduled=len(sample))
    report = dict(run=run,summary=summarize(rows),decisions=rows)
    atomic(ROOT/'report.json',report)
    status('complete',run=run,**report['summary'])


def preflight(sample,run):
    from .week11 import atomic
    from .week11_grade import grade
    from .week13_verify import _monty_pool
    if _monty_pool() is None:
        raise RuntimeError('Monty 1.7.0 required')
    for t in sample:
        if not grade(replace(t,tests=t.sample_tests+t.tests,sample_tests=[]), t.reference_solution):
            raise RuntimeError(f'Reference failed: {t.task_id}')
        if t.task_type == 'bug_fixing' and grade(replace(t,sample_tests=[]),extract_code(t.description)):
            raise RuntimeError(f'Bug not caught: {t.task_id}')
    atomic(ROOT/'preflight.json',dict(run=run,n=len(sample)))
    print('Passed 100 reference answers and 20 negative controls',run,flush=True)


def main():
    args = sys.argv[1:]
    if args == ['--freeze']:
        freeze()
        return
    if (ROOT/'manifest.json').exists():
        raise RuntimeError('Use an isolated working directory; historical grid detected')
    sample,run = load()
    import msvcrt
    import psutil
    import pynvml as nv
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):
        os.environ[key]='2'
    os.environ.update(HF_HOME=str((ROOT/'hf').resolve()), HF_HUB_OFFLINE='1', TEMP=str(Path('tmp').resolve()),
                      TMP=str(Path('tmp').resolve()), TOKENIZERS_PARALLELISM='false', PYTHONUTF8='1')
    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(0)
    if '5090' not in nv.nvmlDeviceGetName(device):
        raise RuntimeError('Unexpected GPU')
    if len(args)==3 and args[0]=='--worker':
        worker(device,sample,run,args[1],list(map(int,args[2].split(','))))
        return
    with (ROOT/'run.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if args == ['--preflight']:
            return preflight(sample,run)
        if args or json.loads((ROOT/'preflight.json').read_text('utf8')) != dict(run=run,n=100):
            raise ValueError('Run matching --preflight first')
        from .week11 import atomic
        path = ROOT/'sealed.json'
        if not path.exists():
            atomic(path,dict(run=run,choices=route_all(sample,run,device)))
        sealed = json.loads(path.read_text('utf8'))
        if sealed['run'] != run:
            raise ValueError('Sealed run mismatch')
        finish(sample,run,sealed['choices'])


if __name__ == '__main__':
    main()
