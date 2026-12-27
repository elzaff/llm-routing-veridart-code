"""Audit the frozen Economy profile. No refit, answer synthesis or missing-cost imputation."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
from math import comb, isfinite
import sys

import numpy as np

from .prompts import extract_code
from .week12_data import ROOT as PILOT, archived, group_key, load_cases, public_draft, public_request
from .week12_policy import EXPERT, FAST, THINK
from .week12_report import _write_csv
from .week15_anchor_replay import (MCI, OUT, grid_cases, pair_cases, smoke_cases, supplement,
                                   transfer_inputs)
from .week15_economy import Economy
from .week15_reviewed import Reviewed
from .week15_economy_study import ORDER, PAIR, RESULTS, _digest, _load, _meta, study


def measure(req, read, *, task, group, kind, repeat=0, seal=None, policy=Economy()):
    """Read a purchased Draft first. Read private scores and costs only after selection."""
    calls = []

    def get(m):
        if m not in ORDER or m in calls or len(calls) >= 2:
            raise ValueError('Invalid call')
        calls.append(m)
        return read(m, True)

    choice = policy.route(req, get, allowed=ORDER)
    trace = dict(task_id=task, calls=calls, returned=choice.returned, reason=choice.reason)
    if (calls != [m for m in (choice.first,choice.second) if m] or choice.returned not in calls
            or seal is not None and seal != trace):
        raise ValueError(f'Invalid or changed choice: {task}')
    evidence = {m:read(m, False) for m in dict.fromkeys([EXPERT,*calls])}
    if any(ok not in (0,1) or tokens<1 or cost<=0 or not isfinite(cost) for ok,tokens,cost in evidence.values()):
        raise ValueError('Invalid measured outcome')
    baseline, tokens, cost = evidence[EXPERT]
    return dict(task_id=task,group=group,repeat=repeat,kind=kind,first=choice.first,second=choice.second,
                returned=choice.returned,reason=choice.reason,first_passed=int(evidence[choice.first][0]),
                passed=int(evidence[choice.returned][0]),expert=int(baseline),
                tokens=sum(evidence[m][1] for m in calls),expert_tokens=tokens,
                cost=sum(evidence[m][2] for m in calls),expert_cost=cost)


def summarize(rows, unit):
    # Resample whole source groups. Retain all repeats together and recompute
    # ratios of totals rather than averaging per-problem percentage savings.
    groups, index = np.unique([r['group'] for r in rows], return_inverse=True)
    totals = np.zeros((len(groups),4))
    np.add.at(totals,index,[(1,r['passed']-r['expert'],r['cost'],r['expert_cost']) for r in rows])
    n,delta,cost,expert_cost = totals.sum(axis=0).tolist()
    rng = np.random.default_rng(42)
    draws = rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=5000) @ totals
    quality = 100*draws[:,1]/draws[:,0]
    saving = 100*(1-draws[:,2]/draws[:,3])
    gain = 100*(1-cost/expert_cost)
    wins = sum(r['passed']>r['expert'] for r in rows)
    losses = sum(r['passed']<r['expert'] for r in rows)
    p = None
    if n==len(groups):
        p = min(1., 2*sum(comb(wins+losses,i) for i in range(min(wins,losses)+1))/2**(wins+losses))
    small = sum(r['first'] in (FAST,THINK) for r in rows)
    return dict(n=len(rows),groups=len(groups),first_small=small,first=Counter(r['first'] for r in rows),
                returned=Counter(r['returned'] for r in rows),calls=sum(1+bool(r['second']) for r in rows),
                expert_calls=sum(EXPERT in (r['first'],r['second']) for r in rows),
                **{k:sum(r[k] for r in rows) for k in ('first_passed','passed','expert','tokens','expert_tokens')},
                wins=wins,losses=losses,delta_pp=100*delta/n,delta_ci95_pp=np.percentile(quality,[2.5,97.5]).tolist(),
                exact_p=p,cost_unit=unit,cost=cost,expert_cost=expert_cost,saved_pct=gain,
                saved_ci95_pct=np.percentile(saving,[2.5,97.5]).tolist(),
                meets_point_target=(delta>0 and gain>=30 and small>n/2) if unit!='output_tokens' else None,
                by_kind={k:{s:sum(r[s] for r in rows if r['kind']==k) for s in ('passed','expert','cost','expert_cost')}
                         for k in sorted({r['kind'] for r in rows})})


def report(name,rows,unit):
    stats = summarize(rows,unit)
    _write_csv(RESULTS/f'{name}.csv',rows)
    print(name,stats['passed'],'vs',stats['expert'],'small',stats['first_small'],'calls',stats['calls'],
          'saved %.2f%%'%stats['saved_pct'],unit,'CI',stats['saved_ci95_pct'],'delta CI',stats['delta_ci95_pp'])
    return stats


def historical(name,cases,unit,policy):
    rows = []
    for i,c in enumerate(cases):
        def read(mode,public):
            d = c.drafts[mode]
            if public:
                return d
            if unit=='active_seconds':
                r = json.loads((MCI/'raw'/mode/f'{i:02}.json').read_text('utf8'))
                if r['task_id']!=c.task_id or r['model']!=mode:
                    raise ValueError('Mismatched grid timing')
                cost = r['seconds']
            elif unit=='batch_gpu_usd':
                cost = c.gpu[mode]
            else:
                cost = d.output_tokens
            return c.truth[mode],d.output_tokens,cost
        rows.append(measure(c.request,read,task=c.task_id,group=c.group,kind=c.task_type,repeat=c.run_id,policy=policy))
    return report(name,rows,unit)


def _archive_transfer(seen):
    """All remaining Week 8 smoke sources; archived, not a new prospective test."""
    root = Path('runs/week8/smoke_25x1x7')

    def records(name, digest):
        data = (root/name).read_bytes().replace(b'\r\n', b'\n')
        if sha256(data).hexdigest() != digest:
            raise ValueError('Week 8 archive changed')
        return map(json.loads, data.splitlines())

    tasks = {t['task_id']:t for t in records('tasks.jsonl','c25a048ce44d972d26701e2dc65ec0f35ba589388f111259db83c30ef0325f84')
             if group_key(t) not in seen}
    cells = {}
    for r in records('runs.jsonl','bb306c455bb637e3db27d31996d3d480037fbf9bf8abbef271a22bca4eeac72d'):
        key = r['task_id'],r['model_id']
        if key[0] not in tasks or key[1] not in ORDER:
            continue
        path = Path(r['raw_output_path'].replace('\\','/'))
        if key in cells or not path.is_relative_to(root/'raw') or '..' in path.parts or r['run_id'] != 0:
            raise ValueError('Unexpected transfer cell')
        cells[key] = dict(r,answer=path.read_text('utf8'))
    if len(tasks)!=3 or len(cells)!=len(ORDER)*len(tasks):
        raise ValueError('Unexpected transfer coverage')
    rows = []
    for tid,t in tasks.items():
        def read(mode,public):
            r = cells[tid,mode]
            if public:
                return public_draft(r,extract_code(r['answer']),True)
            return r['full_tests_ok'],r['output_tokens'],r['cost_usd']
        rows.append(measure(public_request(t),read,task=tid,group=group_key(t),kind=t['task_type'],policy=Reviewed()))
    return report('reviewed_archive3',rows,'batch_gpu_usd')


def development():
    cases,raw = load_cases(PILOT,archived())
    grid,chat,digest = grid_cases()
    history = json.loads((OUT/'anchor'/'summary.json').read_text('utf8'))
    known = cases+grid+pair_cases()
    smoke,smoke_hash,overlap = smoke_cases(known)
    extra = supplement(smoke,transfer_inputs(smoke),MCI/'anchor37/supplement.json')
    if (raw!=history['pilot_sha256'] or digest!=history['grid_sha256'] or smoke_hash!=history['smoke_raw_sha256']
            or extra!=history['supplement_sha256'] or overlap!=37):
        raise ValueError('Development archive changed')
    results = {'reviewed_archive3':_archive_transfer({c.group for c in known+smoke})}
    for prefix,policy in (('',Economy()),('reviewed_',Reviewed())):
        for name,cohort,unit in (('pilot',cases,'batch_gpu_usd'),('grid',grid,'active_seconds'),
                                 ('grid_no_tests',chat,'active_seconds'),('smoke',smoke,'output_tokens')):
            results[prefix+name] = historical(prefix+name,cohort,unit,policy)
    return results


def matched(sample,run):
    root = MCI/'budget'
    seal = json.loads((root/'sealed.json').read_text('utf8'))
    extra = json.loads((root/'supplement.json').read_text('utf8'))
    if seal != dict(run=run,choices=extra['choices']) or extra['run']!=run:
        raise ValueError('Unmatched seal')
    used,rows,reviewed = set(),[],[]
    for i,(task,choice) in enumerate(zip(sample,seal['choices'],strict=True)):
        def read(mode,public):
            key = f'{mode}/{i}'
            old = MCI/'pair100'/'raw'/mode/f'{i:02}.json'
            if i<100 and old.exists():
                r = _load(old,_meta(mode,task,i,PAIR))
            else:
                r = extra['rows'][key]
                if (any(r[k]!=v for k,v in _meta(mode,task,i,run).items()) or r['finish_reason'] not in ('stop','length')
                        or not 0 < r['output_tokens'] <= r['max_tokens'] or r['seconds']>r['wall_seconds']):
                    raise ValueError(f'Invalid supplement: {key}')
                used.add(key)
            if public:
                return public_draft(r,extract_code(r['answer']),True)
            if type(r['full_tests_ok']) is not bool:
                raise ValueError('Missing private grade')
            return r['full_tests_ok'],r['output_tokens'],r['seconds']
        rows.append(measure(public_request(task.to_dict()),read,task=task.task_id,group=task.task_id,
                            kind=task.task_type,seal=choice))
        if i<100:
            reviewed.append(measure(public_request(task.to_dict()),read,task=task.task_id,group=task.task_id,
                                    kind=task.task_type,policy=Reviewed()))
    if used!=extra['rows'].keys() or sum(r['expert'] for r in rows[:100])!=78:
        raise ValueError('Supplement coverage or comparator changed')
    # Post-grading diagnostic only. A perfect chooser cannot fix a joint failure.
    blind = rows[100:]
    if not all(r['first']==FAST and r['second'] in ('',EXPERT) for r in blind):
        raise ValueError('Unexpected blind candidate pair')
    ceiling = sum(max(r['first_passed'],r['expert']) for r in blind)
    return dict(supplement_sha256=_digest(extra),pair100=report('pair100',rows[:100],'active_seconds'),
                blind24=report('blind24',blind,'active_seconds'), blind24_two_draft_ceiling=ceiling,
                reviewed_pair100=report('reviewed_pair100',reviewed,'active_seconds'))


def main():
    sample,run = study()
    result = dict(run=run,bootstrap='paired by source, 5000 samples, seed 42',
                  development=['pilot','grid','grid_no_tests','smoke','pair100'],prospective='blind24',
                  reviewed='Exploratory only. Adapted on Pair100 after the study; not scored on blind24.',
                  **development())
    if sys.argv[1:]==['--development']:
        name = 'development.json'
    else:
        result.update(matched(sample,run))
        name = 'summary.json'
    (RESULTS/name).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
