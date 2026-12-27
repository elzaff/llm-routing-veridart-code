"""Matched replay of optional draft review against the original Week 15 decisions."""
from __future__ import annotations

import csv
from dataclasses import replace
from hashlib import sha256
import json

from .week12_data import MAIN, ROOT, archived, load_cases
from .week12_report import _paired, _write_csv
from .week15 import OUT, Router, _anchored, _summary, replay

RESULTS = OUT / 'review'
CONTROLS = {
    'pilot': '229d40f5fd60cb0a0353768db1bd89d1198bb9e58ec7621d1436e9c2db0dab6d',
    'transfer': '170b589fd4fecb0bec99bfbc6872e95941fb15a0eef19e0ed62f0889ae2b5d29',
}


def evaluate(dataset, cases, policies):
    raw = (OUT / f'{dataset}_decisions.csv').read_bytes().replace(b'\r\n', b'\n')
    if sha256(raw).hexdigest() != CONTROLS[dataset]:
        raise ValueError('Frozen Week 15 decisions changed')
    control = {(r['task_id'], int(r['run_id'])): r for r in csv.DictReader(raw.decode().splitlines())
               if r['policy'] == 'pure'}
    base, reviewed = [], []
    enabled = {k: replace(v, contract_review=True) for k, v in policies.items()}
    for c in cases:
        old = replay(c, policies[c.fold])
        new = replay(c, enabled[c.fold])
        expected = control.pop((c.task_id, c.run_id))
        if any(str(old[k]) != expected[k] for k in ('group', 'first', 'second', 'returned', 'passed', 'gate')):
            raise ValueError(f'Unable to reproduce original decisions: {c.task_id}/{c.run_id}')
        if old['first'] != new['first'] or (not new['reason'].startswith('review:') and new != old):
            raise ValueError('Unexpected change outside second-opinion policy')
        base.append(old)
        reviewed.append(new)
    if control:
        raise ValueError('Unmatched baseline records')
    # Disjoint by construction: one tag per first draft, independently budgeted calls.
    records = {'original': base, 'review': reviewed}
    records['collections_only'] = []
    records['fragments_only'] = []
    for new, old in zip(reviewed, base, strict=True):
        collection = new['reason'] == 'review:collection_disagreement'
        records['collections_only'].append(new if collection else old)
        records['fragments_only'].append(old if collection else new)
    summary = [dict(policy=name, **_summary(rows, base)) for name, rows in records.items()]
    _write_csv(RESULTS / f'{dataset}_summary.csv', summary)
    _write_csv(RESULTS / f'{dataset}_paired.csv', _paired(dataset, records, 'review'))
    _write_csv(RESULTS / f'{dataset}_decisions.csv', reviewed)
    by_reason = []
    for reason in sorted({r['reason'] for r in reviewed if r['reason'].startswith('review:')}):
        affected = [(r, old) for r, old in zip(reviewed, base, strict=True) if r['reason'] == reason]
        current, before = zip(*affected)
        by_reason.append(dict(reason=reason, groups=len({r['group'] for r in current}),
                              changed=sum(r['returned'] != old['returned'] for r, old in affected),
                              **_summary(current, before)))
    _write_csv(RESULTS / f'{dataset}_triggers.csv', by_reason)
    print(dataset, summary[1], flush=True)


def run():
    RESULTS.mkdir(exist_ok=True)
    frozen = json.loads((OUT / 'manifest.json').read_text(encoding='utf8'))
    small, digest = load_cases(ROOT, archived())
    if digest != frozen['pilot']['raw']:
        raise ValueError('Pilot output archive changed')
    modes = tuple(sorted(small[0].drafts))
    folds = {}
    for fold in range(5):
        train = [c for c in small if c.fold != fold]
        held = {c.group for c in small if c.fold == fold}
        if not held or any(c.group in held for c in train):
            raise ValueError('Fold leakage')
        folds[fold] = _anchored(train, modes)
    evaluate('pilot', small, folds)
    for filename in ('router.json', 'router_non_thinking.json'):
        model = Router.load(OUT / filename)
        enabled = replace(model, contract_review=True)
        enabled.save(RESULTS / filename)
        if Router.load(RESULTS / filename) != enabled:
            raise ValueError('Export lost review configuration')
    excluded = {c.group for c in small}
    large, digest = load_cases(MAIN, {}, excluded)
    if digest != frozen['transfer']['raw'] or any(c.group in excluded for c in large):
        raise ValueError('Changed transfer candidates or group overlap')
    reduced = Router.load(OUT / 'router_non_thinking.json')
    evaluate('transfer', large, dict.fromkeys(range(5), reduced))


if __name__ == '__main__':
    run()
