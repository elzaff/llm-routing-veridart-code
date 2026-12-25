"""Week 12: run from the project root with python -B -m pipeline.week12."""
from __future__ import annotations

import os

if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '2'

from collections import Counter, defaultdict
import csv
from dataclasses import replace
from itertools import combinations
import json
from statistics import fmean
from time import perf_counter, perf_counter_ns

from threadpoolctl import threadpool_limits

from .week12_comparator import corrected_policy
from .week12_data import HASHES, MAIN, MAIN_TRACE, ROOT, TINY, archived, load_cases
from .week12_policy import (
    Decision, EXPERT, FAST, ORIGINAL, PENALTIES, PLAIN, THINK, Router, fit_routers, initial,
)
from .week12_replay import OUT as V0_RESULTS
from .week12_report import write_report

OUT = V0_RESULTS.parent
RESULTS = OUT / 'results_v2'
PILOT_MODES = (FAST, THINK, EXPERT, PLAIN)
TRANSFER_MODES = (FAST, PLAIN, TINY)


def save(name, rows):
    with (RESULTS / name).open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def bill(case, decision, other):
    first, second = decision.first, decision.second
    if decision.returned not in (first, second) or not decision.returned:
        raise ValueError('Returning an unpurchased candidate')
    if second and (other.task_id != case.task_id or (second == first and other.run_id == case.run_id)):
        raise ValueError('A retry must be a different sample of the same problem')
    winner = other if second and decision.returned == second else case
    return (winner.truth[decision.returned], case.api[first] + (other.api[second] if second else 0.),
            case.gpu[first] + (other.gpu[second] if second else 0.))


def _observe(case, policy, other):
    purchased = []

    def get(model):
        if len(purchased) >= 2:
            raise ValueError('Two-call cap exceeded')
        source = other if purchased else case
        purchased.append(model)
        return source.drafts[model]

    start = perf_counter_ns()
    choice = policy(case, get)
    micros = (perf_counter_ns() - start) / 1000
    if isinstance(choice, str):
        choice = Decision(purchased[0], purchased[1] if len(purchased) > 1 else '', choice, 0.)
    if purchased != list(filter(None, (choice.first, choice.second))):
        raise ValueError('Decision and paid calls disagree')
    return choice, micros


def replay_one(case, policy, expert, label, other=None):
    other = case if other is None else other
    choice, micros = _observe(case, policy, other)
    passed, api, gpu = bill(case, choice, other)
    return dict(task_id=case.task_id, group=case.group, task_type=case.task_type,
                fold=case.fold, run_id=case.run_id, policy=label, first=choice.first,
                second=choice.second, returned=choice.returned, passed=passed,
                reference=case.truth[expert], api=api, gpu=gpu, latency_us=micros,
                first_pass=case.truth[choice.first], first_valid=int(case.drafts[choice.first].valid),
                gain=choice.gain, second_run=other.run_id if choice.second else '')


def v0(case, get, expert):
    first = initial(case.request, expert)
    draft = get(first)
    if first != expert and not draft.valid:
        get(expert)
        return expert
    return first


def fixed(model):
    def policy(case, get):
        get(model)
        return model
    return policy


def retry(case, get, expert):
    if not get(expert).valid:
        get(expert)
    return expert


def _policy(router):
    return lambda c, get: router.route(c.request, get)


def validation_choice(routers, validation, cap):
    # No outer-test scores, prices or outcomes enter threshold / menu selection.
    options = []
    for model in routers:
        for penalty in PENALTIES:
            router = replace(model, penalty=penalty)
            wins = cost = 0.
            for c in validation:
                response = router.route(c.request, c.drafts.__getitem__)
                y, price, _ = bill(c, response, c)
                wins += y
                cost += price
            cost /= len(validation)
            # Prefer within-budget quality, then cheaper and smaller. If none fit,
            # use the cheapest; do not retrofit an outer-fold cost cutoff.
            key = (cost > cap, -wins if cost <= cap else 0, cost, len(router.modes), -penalty)
            options.append((key, router, cost))
    _, selected, cost = min(options, key=lambda opt: opt[0])
    return selected, cost


def tune(train, expert, inner_fold, cap, pilot, ablations=True):
    calibration = [c for c in train if c.fold == inner_fold]
    proper = [c for c in train if c.fold != inner_fold]
    modes = PILOT_MODES if pilot else TRANSFER_MODES
    menus = [modes[:3], modes] if pilot else [modes]
    bundles = {menu: fit_routers(proper, menu, expert) for menu in menus}
    best, price = validation_choice([b['gain'] for b in bundles.values()], calibration, cap)
    full = {menu: fit_routers(train, menu, expert) for menu in menus}
    routers = {'v2': replace(full[best.modes]['gain'], penalty=best.penalty)}
    if ablations:
        for family in ('failure', 'replace'):
            model, _ = validation_choice([bundles[best.modes][family]], calibration, cap)
            routers[family] = replace(full[best.modes][family], penalty=model.penalty)
        if pilot:
            for menu in menus:
                model, _ = validation_choice([bundles[menu]['gain']], calibration, cap)
                routers[f'menu_{len(menu)}'] = replace(full[menu]['gain'], penalty=model.penalty)
            # Same checkpoint for 4B non-thinking vs thinking: remove Instruct-2507.
            same = tuple(ORIGINAL if m == FAST else m for m in best.modes)
            routers['same_checkpoint'] = replace(fit_routers(train, same, expert, ORIGINAL)['gain'],
                                                 penalty=best.penalty)
    return routers, price


def mixture(train, target):
    """Exact expected outcome of a two-model lottery at a training-only budget."""
    models = sorted(train[0].truth)
    q = {m: fmean(c.truth[m] for c in train) for m in models}
    price = {m: fmean(c.api[m] for c in train) for m in models}
    target = max(target, min(price.values()))
    pairs = [(q[m], m, m, 0.) for m in models if price[m] <= target]
    for a, b in combinations(sorted(models, key=price.get), 2):
        if price[a] < target < price[b]:
            weight = (target - price[a]) / (price[b] - price[a])
            pairs.append((q[a] * (1 - weight) + q[b] * weight, a, b, weight))
    _, a, b, p = max(pairs)
    return a, b, p, max(models, key=lambda m: (q[m], -price[m])), price


def expected_rows(c, base, trace, mix):
    a, b, p = mix[:3]
    prefix = dict(base, first_pass='', first_valid='', latency_us='', gain='')
    historical = trace[c.task_id]
    yield dict(prefix, policy='legacy', first='archive', returned=historical['action'],
               passed=float(historical['pass_rate']), api=float(historical['mean_cost']), gpu='')
    yield dict(prefix, policy='random_mix', first='mixture', returned=f'{a}|{b}:{p:.6f}',
               passed=(1-p)*c.truth[a] + p*c.truth[b], api=(1-p)*c.api[a] + p*c.api[b],
               gpu=(1-p)*c.gpu[a] + p*c.gpu[b])


def pairing_audit(test, policies, lookup, repeats, pool):
    """Average over every second draw conditional on each first draw, per task."""
    totals = defaultdict(lambda: [0., 0., 0., 0])
    for c in test:
        for label in ('v2', 'v0', 'retry'):
            offsets = range(1, repeats) if label == 'retry' else range(repeats)
            for k in offsets:
                alt = lookup[c.task_id, (c.run_id + k) % repeats]
                d, _ = _observe(c, policies[label], alt)
                y, price, gpu = bill(c, d, alt)
                row = totals[c.task_id, label]
                row[0] += y
                row[1] += price
                row[2] += gpu
                row[3] += 1
    return [dict(pool=pool, task_id=tid, group=lookup[tid, 0].group, policy=label,
                 pass_rate=y/n, api=price/n, gpu=gpu/n, ordered_pairs=n)
            for (tid, label), (y, price, gpu, n) in totals.items()]


def run_pool(cases, trace, pilot, deadline):
    pool = 'pilot' if pilot else 'transfer'
    expert, repeats = (EXPERT, 3) if pilot else (PLAIN, 5)
    lookup = {(c.task_id, c.run_id): c for c in cases}
    rows, pairs, selected = [], [], []
    for fold in range(5):
        if perf_counter() >= deadline:
            raise TimeoutError('Week 12 replay exceeded 30 minutes')
        train = [c for c in cases if c.fold != fold]
        test = [c for c in cases if c.fold == fold]
        inner = (fold + 1) % 5
        cap = 5.409149 / 1000 if pilot else fmean(c.api[expert] for c in train)
        routers, cost = tune(train, expert, inner, cap, pilot)
        mix = mixture(train, cost)
        policies = {'expert': fixed(expert), 'best_fixed': fixed(mix[3]),
                    'v0': lambda c, get: v0(c, get, expert),
                    'retry': lambda c, get: retry(c, get, expert),
                    'corrected': corrected_policy(train, test, expert)}
        policies.update({name: _policy(r) for name, r in routers.items()})
        for c in test:
            base = replay_one(c, policies['expert'], expert, 'expert')
            rows.extend(expected_rows(c, base, trace, mix))
            for label, fn in policies.items():
                alt = lookup[c.task_id, (c.run_id + 1) % repeats] if label == 'retry' else c
                record = base if label == 'expert' else replay_one(c, fn, expert, label, alt)
                if label == 'v2':
                    blinded = replace(c, truth={}, api={}, gpu={}, task_type='', source='')
                    expected = Decision(record['first'], record['second'], record['returned'], record['gain'])
                    if _observe(blinded, fn, blinded)[0] != expected:
                        raise ValueError('Routing used evaluator-only metadata')
                rows.append(record)
        pairs.extend(pairing_audit(test, policies, lookup, repeats, pool))
        if pilot:
            for label, flags in [('no_test_list', dict(no_list=True)), ('no_templates', dict(templates=False))]:
                restricted = [c.restricted(**flags) for c in train]
                r, _ = tune(restricted, expert, inner, cap, pilot, ablations=False)
                for c in test:
                    rows.append(replay_one(c.restricted(**flags), _policy(r['v2']), expert, label))
        model = routers['v2']
        selected.append(dict(pool=pool, fold=fold, modes='|'.join(model.modes), penalty=model.penalty,
                             validation_fold=inner, validation_usd_1k=cost * 1000,
                             mix_a=mix[0], mix_b=mix[1], mix_prob_b=mix[2],
                             train_mean_costs=json.dumps(mix[4], sort_keys=True)))
    if pilot:
        counts = Counter((r['modes'], r['penalty']) for r in selected)
        menu, penalty = counts.most_common(1)[0][0]
        router = replace(fit_routers(cases, menu.split('|'), expert)['gain'], penalty=penalty)
        router.save(RESULTS / 'router.json')
        restored = Router.load(RESULTS / 'router.json')
        for c in cases:
            if restored.route(c.request, c.drafts.__getitem__) != router.route(c.request, c.drafts.__getitem__):
                raise ValueError('Router export changed predictions')
    return rows, pairs, selected


def sensitivity(pool, cases, rows, pairs, selected):
    costs = {r['fold']: json.loads(r['train_mean_costs']) for r in selected}
    by_label = defaultdict(list)
    by_task = defaultdict(list)
    for r in rows:
        if r['policy'] in ('legacy', 'random_mix'):
            continue
        by_label[r['policy']].append(r)
    for r in pairs:
        by_task[r['policy']].append(r)
    public = {c.task_id: c.has_tests for c in cases}
    lookup = {(c.task_id, c.run_id): c for c in cases}
    result = []
    for label, records in by_label.items():
        avg = []
        joint = 0
        for r in records:
            rates = costs[r['fold']]
            avg.append(rates[r['first']] + rates.get(r['second'], 0.))
            index = r['second_run'] if r['second'] == r['returned'] else r['run_id']
            answer = lookup[r['task_id'], index].drafts[r['returned']]
            joint += r['passed'] and (not public[r['task_id']] or answer.valid)
        paired = by_task[label]
        result.append(dict(pool=pool, policy=label, mean_price_usd_1k=1000 * fmean(avg),
                           full_and_public_pct=100 * joint / len(records),
                           all_pairings_pct=100 * fmean(r['pass_rate'] for r in paired) if paired else '',
                           all_pairings_usd_1k=1000 * fmean(r['api'] for r in paired) if paired else ''))
    return result


def main():
    start = perf_counter()
    RESULTS.mkdir(exist_ok=True, parents=True)
    train_trace = archived()
    small, small_hash = load_cases(ROOT, train_trace)
    large_trace = archived(MAIN_TRACE)
    large, large_hash = load_cases(MAIN, large_trace, {c.group for c in small})
    if {c.group for c in large} & {c.group for c in small}:
        raise ValueError('Pilot group in transfer set')
    with threadpool_limits(limits=2):
        pilot, pairs, selected = run_pool(small, train_trace, True, start + 1800)
        for name, expected in [('expert', 447), ('v0', 462), ('legacy', 458)]:
            if round(sum(r['passed'] for r in pilot if r['policy'] == name)) != expected:
                raise ValueError(f'Historical control failed: {name}')
        save('pilot_decisions.csv', pilot)
        transfer, more_pairs, more_selected = run_pool(large, large_trace, False, start + 1800)
        save('transfer_decisions.csv', transfer)
        save('pairings.csv', pairs + more_pairs)
        save('selection.csv', selected + more_selected)
        controls = sensitivity('pilot', small, pilot, pairs, selected)
        controls.extend(sensitivity('transfer', large, transfer, more_pairs, more_selected))
        save('sensitivity.csv', controls)
        write_report(OUT, pilot, transfer, perf_counter() - start)
    metadata = dict(inputs={str(k): v for k, v in HASHES.items()}, pilot_raw=small_hash,
                    transfer_raw=large_hash, duration_seconds=perf_counter() - start,
                    bootstrap_seed=42, threads=2, max_calls=2)
    (RESULTS / 'manifest.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
