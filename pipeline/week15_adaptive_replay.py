"""CPU only. Replay fixed observed drafts, then simulate interruption of reasoning retries.

Usage: python -B -m pipeline.week15_adaptive_replay from the project root.
"""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path

from .prompts import extract_code
from .week12_data import ROOT, archived, load_cases, public_draft
from .week12_policy import EXPERT, FAST, THINK
from .week12_report import _write_csv
from .week15_adaptive import Adaptive, Budget
from .week15_anchor_replay import MCI, OUT, REDUCED, pair_cases, smoke_cases
from .week15_cascade_replay import grid_cases
from .week15_economy_replay import summarize
from .week15_economy_study import ORDER, PAIR, RESULTS as PRIOR, study
from .week15_grid import MODES, _digest, _load, _meta, _path
from .week15_reviewed import Reviewed

RESULTS = OUT/'adaptive'
# No limit on first generation. Same fixed schedule on every cohort. Do not
# select a different winner per set. Include flat limits as cost controls.
SCHEDULES = {
    'adaptive': Budget(4096, 12288),
    'conservative': Budget(8192, 16384),
    'tight': Budget(2048, 8192),
    **{f'flat_{k}': Budget(k,k) for k in (2048,4096,8192,12288)},
}


def pair_inputs(prior):
    cases = pair_cases()
    sample,run = study()
    data = json.loads((MCI/'budget'/'supplement.json').read_text('utf8'))
    if _digest(data) != prior['supplement_sha256'] or data['run'] != run or run != prior['run']:
        raise ValueError('Budget archive changed')
    for i,c in enumerate(cases):
        for m in ORDER:
            old = MCI/'pair100'/'raw'/m/f'{i:02}.json'
            if old.exists():
                row = _load(old,_meta(m,sample[i],i,PAIR))
            else:
                row = data['rows'].get(f'{m}/{i}')
                if row is None:
                    continue
                if any(row[k]!=v for k,v in _meta(m,sample[i],i,run).items()):
                    raise ValueError('Budget row changed')
            if row['task_id'] != c.task_id or type(row['full_tests_ok']) is not bool:
                raise ValueError('Mismatched task or grade')
            c.drafts[m] = public_draft(row,extract_code(row['answer']),True)
            c.truth[m] = int(row['full_tests_ok'])
            c.gpu[m] = row['seconds']
    return cases


def cohorts():
    prior = json.loads((PRIOR/'summary.json').read_text('utf8'))
    anchor = json.loads((OUT/'anchor'/'summary.json').read_text('utf8'))
    pilot,pilot_hash = load_cases(ROOT,archived())
    grid,chat,grid_hash = grid_cases()
    pair = pair_inputs(prior)
    smoke,smoke_hash,_ = smoke_cases(pilot+grid+pair)
    if (pilot_hash,grid_hash,smoke_hash) != (anchor['pilot_sha256'],anchor['grid_sha256'],anchor['smoke_raw_sha256']):
        raise ValueError('Historical source changed')
    groups = set()
    for cases in (pilot, grid, pair, smoke):
        current = {c.group for c in cases}
        if current & groups:
            raise ValueError('Overlapping source groups')
        groups.update(current)
    for i,c in enumerate(grid):
        for m in MODES:
            row = json.loads(_path(m,i).read_text('utf8'))
            if row['task_id']!=c.task_id or row['model']!=m:
                raise ValueError('Mismatched grid timing')
            c.gpu[m] = row['seconds']
        chat[i].gpu = c.gpu
    for c in smoke:
        c.gpu = {m:d.output_tokens for m,d in c.drafts.items()}
    # Pair100 has incomplete purchases: advertise a single menu for all 100
    # prompts. Missing calls raise, never adapt the menu to observed outcomes.
    return prior, [
        ('pilot',pilot,tuple(MODES),'batch_gpu_usd'),
        ('grid',grid,tuple(MODES),'active_seconds'),
        ('grid_no_tests',chat,tuple(MODES),'active_seconds'),
        ('pair100',pair,ORDER,'active_seconds'),
        ('smoke_reduced',smoke,REDUCED,'output_tokens'),
    ]


def play(c, menu, policy, budget=None):
    calls = []
    tokens = 0
    interrupted = False
    def buy(m, limit=None):
        nonlocal tokens, interrupted
        if m in calls or len(calls)>=2 or m not in menu:
            raise ValueError('Invalid purchase')
        if m not in c.drafts:
            raise ValueError(f'Missing purchase: {c.task_id}/{m}')
        calls.append(m)
        d = c.drafts[m]
        # At a tighter budget, require a stop before the boundary. Do not
        # inspect the late answer or assume that a partial program passes.
        if limit is not None and d.output_tokens >= limit:
            tokens += limit
            interrupted = True
            return None
        tokens += d.output_tokens
        return d

    decision = (policy.route(c.request,buy,allowed=menu) if budget is None else
                policy.route_budgeted(c.request,buy,budget,allowed=menu))
    if calls != [m for m in (decision.first,decision.second) if m] or decision.returned not in calls:
        raise ValueError('Invalid immutable selection')
    if interrupted and decision.returned != decision.first:
        raise ValueError('Late answer leaked')
    # No measured wall time for a shortened call. Compare token totals only.
    expert_tokens = c.drafts[EXPERT].output_tokens
    if budget is None:
        cost,control = fsum(c.gpu[m] for m in calls),c.gpu[EXPERT]
        if not (0 < cost < float('inf') and 0 < control < float('inf')):
            raise ValueError('Missing measured cost')
    else:
        cost,control = tokens,expert_tokens
    return dict(task_id=c.task_id,group=c.group,repeat=c.run_id,kind=c.task_type,
                first=decision.first,second=decision.second,returned=decision.returned,reason=decision.reason,
                interrupted=interrupted,first_passed=c.truth[decision.first],passed=c.truth[decision.returned],
                public_and_private=int(c.truth[decision.returned] and c.drafts[decision.returned].valid),
                expert=c.truth[EXPERT],tokens=tokens,expert_tokens=expert_tokens,cost=cost,expert_cost=control)


def _comparison(rows, baseline, unit):
    # Replicates of one source move together. The exact sign-flip null swaps
    # profiles per source, preserving the number and magnitude of nonzero gaps.
    paired = []
    shifts = Counter()
    for a,b in zip(rows,baseline,strict=True):
        if any(a[k]!=b[k] for k in ('group','task_id','repeat')):
            raise ValueError('Cannot pair different tasks')
        paired.append(dict(a,expert=b['passed'],expert_cost=b['cost']))
        shifts[a['group']] += a['passed']-b['passed']
    observed = abs(sum(shifts.values()))
    counts = Counter({0:1})
    for change in shifts.values():
        if change:
            old,counts = counts,Counter()
            for score,n in old.items():
                counts[score+change] += n
                counts[score-change] += n
    stats = summarize(paired,unit)
    result = {k:stats[k] for k in ('wins','losses','delta_pp','delta_ci95_pp','saved_pct','saved_ci95_pct')}
    result['exact_group_p'] = sum(n for score,n in counts.items() if abs(score)>=observed)/sum(counts.values())
    result['worst_leave_group_out_net'] = sum(shifts.values())-max(shifts.values())
    return result


def _point(rows):
    return dict(passed=sum(r['passed'] for r in rows),calls=sum(1+bool(r['second']) for r in rows),
                interrupted=sum(r['interrupted'] for r in rows),
                output_tokens=sum(r['tokens'] for r in rows),
                saved_tokens_pct=100*(1-sum(r['tokens'] for r in rows)/sum(r['expert_tokens'] for r in rows)))


def _previous_pilot(cases, rows):
    """Check the best prior pilot profile, not just the cheaper Reviewed baseline."""
    with (OUT/'review'/'pilot_decisions.csv').open(encoding='utf8') as stream:
        old = {(r['task_id'],int(r['run_id'])):r for r in csv.DictReader(stream)}
    baseline = []
    for c,row in zip(cases,rows,strict=True):
        record = old.pop((c.task_id,c.run_id))
        calls = [m for m in (record['first'],record['second']) if m]
        passed = c.truth[record['returned']]
        cost = fsum(c.gpu[m] for m in calls)
        if (record['returned'] not in calls or c.group!=record['group'] or passed!=int(record['passed'])
                or not isclose(cost,float(record['gpu']))):
            raise ValueError('Prior pilot decision changed')
        baseline.append(dict(row,passed=passed,cost=cost))
    if old or sum(r['passed'] for r in baseline)!=483:
        raise ValueError('Prior pilot coverage changed')
    return _comparison(rows,baseline,'batch_gpu_usd')


def evaluate(name,cases,menu,unit,prior):
    reviewed = Reviewed()
    adaptive = Adaptive()
    baseline = [play(c,menu,reviewed) for c in cases]
    rows = [play(c,menu,adaptive) for c in cases]
    stats = summarize(rows,unit)
    control = summarize(baseline,unit)
    if name!='smoke_reduced':
        previous = prior['reviewed_'+name]
        if any(not isclose(control[k],previous[k]) for k in ('passed','expert','cost','expert_cost','calls','tokens')):
            raise ValueError(f'Changed Reviewed control: {name}')
    expert = [dict(r,passed=r['expert'],cost=r['expert_cost']) for r in rows]
    comparison = _comparison(rows,baseline,unit)
    ceiling = sum(max(c.truth.values()) for c in cases)
    coverage = Counter(m for c in cases for m in c.drafts)
    result = dict(menu=menu,observed=coverage,observed_ceiling=ceiling,reviewed=control,full=stats,
                  versus_reviewed=comparison,versus_8b=_comparison(rows,expert,unit),
                  mode_calls=Counter(m for r in rows for m in (r['first'],r['second']) if m),
                  theoretical_min_cost_at_ceiling=fsum(min(c.gpu[m] for m,ok in c.truth.items() if ok==max(c.truth.values())) for c in cases))
    result['public_and_private'] = sum(r['public_and_private'] for r in rows)
    if name=='pilot':
        result['versus_previous_review'] = _previous_pilot(cases,rows)
    if set(menu)==set(MODES):
        reduced = [play(c,ORDER,adaptive) for c in cases]
        result['four_mode_ablation'] = summarize(reduced,unit)
    # The cap is always on the last purchase. It cannot change the first
    # purchase or whether a second one is made.
    frontier = {'uncapped':_point(rows)}
    for label,cap in SCHEDULES.items():
        replay = [play(c,menu,adaptive,cap) if r['second'].endswith('-think') else r
                  for c,r in zip(cases,rows,strict=True)]
        frontier[label] = _point(replay)
        if label=='adaptive':
            token_costs = [dict(r,cost=r['tokens'],expert_cost=r['expert_tokens']) for r in replay]
            result['limited'] = summarize(token_costs,'output_tokens')
            for row,sim,base in zip(rows,replay,baseline,strict=True):
                row.update(reviewed=base['passed'],reviewed_cost=base['cost'],limited_tokens=sim['tokens'],
                           limited_passed=sim['passed'],limited_returned=sim['returned'],limited_stop=sim['interrupted'])
    result['token_frontier'] = frontier
    _write_csv(RESULTS/f'{name}.csv',rows)
    print(name,stats['passed'],'vs Reviewed',control['passed'],'vs 8B',stats['expert'],
          f"saved {stats['saved_pct']:.2f}% {unit}", 'vs Reviewed',comparison,
          'limited',frontier['adaptive'],flush=True)
    return result


def main():
    prior,groups = cohorts()
    RESULTS.mkdir(exist_ok=True)
    result = dict(policy_sha256=sha256(Path(__file__).with_name('week15_adaptive.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
                  supplement_sha256=prior['supplement_sha256'],schedules={k:asdict(v) for k,v in SCHEDULES.items()},
                  design='Exploratory offline replay on inspected archives. Full uses measured costs. Limited uses '
                         'output tokens only: stop at retry ceiling, retain first. No shortened GPU time inferred. '
                         'Bootstrap by source, 5000 draws seed 42; paired group sign flips, two-sided, unadjusted. '
                         'Chat repeats grid. Smoke restricted to shared three modes. Blind24 excluded.')
    for name,cases,menu,unit in groups:
        result[name] = evaluate(name,cases,menu,unit,prior)
    (RESULTS/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
