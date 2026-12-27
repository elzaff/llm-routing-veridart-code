"""Fill only missing calls for Pair100 and run a separate blind, tested SWE block.

Freeze locally. Run preflight, fast, expert, plain, finish in that order from the
existing MCI Pair100 workspace. Never write in the original run's directory.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

from .prompts import extract_code, render_prompt
from .schema import Task
from .week12_data import public_draft, public_request
from .week12_policy import EXPERT, FAST, PLAIN
from .week15_economy import Economy
from .week15_grid import CHECKPOINTS, MODES, OUT, _digest, _load, _meta, _path
from .week15_pair import ORDER, load

ROOT = Path('runs/budget')
RESULTS = OUT/'economy'
MANIFEST = RESULTS/'manifest.json'
POLICY = '308fbd6d153e496e925ef46df785e3428c7e5c408e3cf96bb3ec3c28f9cee3b0'
PAIR = '938cd07f2d5ab033caef823335403302a2f7785f4e46f5dc0046f852a3dabba2'


def inputs():
    return {name:sha256(Path(__file__).with_name(name+'.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            for name in ('week15_economy','week15_guarded','week15_anchor')}


def freeze():
    from . import week15_blind_algorithms, week15_blind_interfaces
    from .week12_data import MAIN, ROOT as PILOT
    from .week15_holdout import tasks

    previous, run = load()
    new = [replace(t, task_id='blind24/'+t.task_id.split('/')[-1], dataset='blind24')
           for module in (week15_blind_interfaces,week15_blind_algorithms) for t in module.tasks()]
    counts = Counter(t.task_type for t in new)
    if (run != PAIR or inputs()['week15_economy'] != POLICY
            or counts != dict.fromkeys(('algorithm','function_writing','bug_fixing'),8)):
        raise ValueError('Unexpected split or policy')
    norm = lambda s: ''.join(s.casefold().split())
    seen = set()
    names = set()
    for t in previous + tasks():
        seen.update((norm(t.description),norm(render_prompt(t))))
        names.add(t.task_id.split('/')[-1])
    for source in (MAIN, PILOT, Path('runs/smoke_think')):
        with (source/'tasks.jsonl').open(encoding='utf8') as stream:
            for r in map(json.loads,stream):
                seen.update((norm(r['description']),norm(render_prompt(Task.from_dict(r)))))
    for t in new:
        texts = {norm(t.description),norm(render_prompt(t))}
        name = t.task_id.split('/')[-1]
        if (name in names or seen & texts or not public_request(t.to_dict()).has_tests
                or len(t.tests)<5 or not t.reference_solution):
            raise ValueError(f'Overlap or insufficient checks: {name}')
        names.add(name)
        seen.update(texts)
    spec = dict(pair_run=run, policy=inputs(), blind=[t.to_dict() for t in new], categories=counts,
                endpoint='Full tests, Economy vs same fixed 8B Thinking draw. No tuning on blind24.',
                cost='Sum active decode seconds for both purchases; exclude loading, grading and deliberate idle.',
                target='Strictly more passes and >=30% less active decode time; report all results.',
                caps={'thinking':16384,'direct':8192}, seed='42 + global index', menu=list(ORDER))
    RESULTS.mkdir(exist_ok=True)
    with MANIFEST.open('x',encoding='utf8') as stream:
        json.dump(spec,stream,indent=2)
    print('Frozen',_digest(spec),counts)


def study():
    old, run = load()
    spec = json.loads(MANIFEST.read_text('utf8'))
    if not (run == spec['pair_run'] == PAIR and spec['policy'] == inputs()
            and spec['policy']['week15_economy'] == POLICY and len(spec['blind']) == 24):
        raise ValueError('Study changed')
    return old+[Task.from_dict(t) for t in spec['blind']], _digest(spec)


def path(m,i):
    return ROOT/'raw'/m/f'{i:03}.json'


def row(m,i,t,run):
    if i<100 and _path(m,i).exists():
        return _load(_path(m,i),_meta(m,t,i,PAIR))
    return _load(path(m,i),_meta(m,t,i,run))


def schedule(mode, sample, run):
    for i,t in enumerate(sample):
        if mode == EXPERT:
            if i>=100:
                yield i
            continue
        req = public_request(t.to_dict())
        if mode == FAST and req.has_tests and (i>=100 or not _path(FAST,i).exists()):
            yield i
        if mode == PLAIN and req.kind=='program' and row(FAST,i,t,run)['finish_reason']=='length':
            yield i


def preflight(sample,run):
    from .week11 import atomic
    from .week11_grade import grade
    from .week13_verify import _monty_pool
    if _monty_pool() is None:
        raise RuntimeError('Monty 1.7.0 required')
    for t in sample[100:]:
        if not grade(replace(t,tests=t.sample_tests+t.tests,sample_tests=[]),t.reference_solution):
            raise ValueError(f'Invalid reference {t.task_id}')
        if t.task_type=='bug_fixing' and grade(replace(t,sample_tests=[]),extract_code(t.description)):
            raise ValueError(f'Bug not caught: {t.task_id}')
    atomic(ROOT/'preflight.json',dict(run=run,n=24,negative=8))
    print('24 references and 8 buggy controls passed',run,flush=True)


def decode(mode,sample,run):
    from .week11 import PAUSED, atomic, nv, pressure
    from .week11_decode import Decoder, torch
    from .week11_weights import fetch_revision
    pending = [i for i in schedule(mode,sample,run) if not path(mode,i).exists()]
    if not pending:
        print('No missing',mode,flush=True)
        return
    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(0)
    if '5090' not in nv.nvmlDeviceGetName(device):
        raise RuntimeError('Unexpected GPU')

    def guard(reserved=None):
        reason = pressure(device,reserved,root=ROOT)
        if reason:
            print('Yielding:',reason,flush=True)
            raise SystemExit(PAUSED)

    guard()
    folder = fetch_revision(ROOT,*CHECKPOINTS[MODES[mode]])
    guard()
    path(mode,0).parent.mkdir(exist_ok=True,parents=True)
    decoder = Decoder(folder,thinking=mode.endswith('-think'))
    guard(torch.cuda.memory_reserved())
    decoder.check(sample[pending[0]])
    print('Parity passed',mode,len(pending),flush=True)
    for n,i in enumerate(pending,1):
        guard(torch.cuda.memory_reserved())
        t = sample[i]
        meta = _meta(mode,t,i,run)
        answer, = decoder.generate(t,meta['seed'],guard,
            lambda count,wall: atomic(ROOT/'progress.json',dict(mode=mode,index=i,tokens=count,wall=wall)),
            caps=(meta['max_tokens'],))
        atomic(path(mode,i),dict(answer,**meta))
        print('Decoded',mode,n,'/',len(pending),'index',i,answer['output_tokens'],answer['finish_reason'],flush=True)


def finish(sample,run):
    from .execution import compile_candidate
    from .week11 import atomic
    from .week11_grade import grade
    choices, extra = [], {}
    for i,t in enumerate(sample):
        req = public_request(t.to_dict())
        calls = []

        def get(m):
            if len(calls)>=2 or m in calls or m not in ORDER:
                raise ValueError('Invalid purchase')
            calls.append(m)
            r = row(m,i,t,run)
            code = extract_code(r['answer'])
            if 'sample_tests_ok' not in r:
                r['compile_ok'],_ = compile_candidate(code)
                r['sample_tests_ok'] = r['compile_ok'] and (not t.sample_tests or
                    grade(replace(t,tests=t.sample_tests,sample_tests=[]),r['answer']))
                extra[f'{m}/{i}'] = r
            return public_draft(r,code,True)

        d = Economy().route(req,get,allowed=ORDER)
        if d.returned not in calls or calls != [m for m in (d.first,d.second) if m]:
            raise ValueError('Trace mismatch')
        choices.append(dict(task_id=t.task_id,calls=calls,returned=d.returned,reason=d.reason))
        if i>=100 and EXPERT not in calls:
            extra[f'{EXPERT}/{i}'] = row(EXPERT,i,t,run)
    seal = dict(run=run,choices=choices)
    sealed = ROOT/'sealed.json'
    if sealed.exists() and json.loads(sealed.read_text('utf8'))!=seal:
        raise ValueError('Decisions already locked')
    atomic(sealed,seal)
    print('Choices locked',len(choices),len(extra),flush=True)
    for key,r in extra.items():
        t = sample[int(key.split('/')[1])]
        r['full_tests_ok'] = grade(replace(t,sample_tests=[]),r['answer'])
    atomic(ROOT/'supplement.json',dict(**seal,rows=extra))
    print('Grading complete',run,flush=True)


def main(stage):
    if stage=='freeze':
        return freeze()
    import msvcrt
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    sample,run = study()
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/'run.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if stage=='preflight':
            return preflight(sample,run)
        if json.loads((ROOT/'preflight.json').read_text('utf8')) != dict(run=run,n=24,negative=8):
            raise ValueError('Run matching preflight first')
        if stage=='finish':
            return finish(sample,run)
        decode({'fast':FAST,'expert':EXPERT,'plain':PLAIN}[stage],sample,run)


if __name__=='__main__':
    main(sys.argv[1])
