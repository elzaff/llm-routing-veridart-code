"""Build a portable policy from fully labeled, local model comparisons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .week12_policy import Draft, Request
from .week15_policy import Observation, fit


def read_rows(path):
    modes = None
    with path.open(encoding='utf8') as stream:
        for number, text in enumerate(stream, start=1):
            record = json.loads(text)
            req = Request.parse(record['prompt'], record['has_tests'])
            models = record['models']
            if modes is None:
                modes = tuple(models)
            if not modes or set(modes) != set(models) or type(req.has_tests) is not bool:
                raise ValueError(f'Inconsistent model menu or public checks at row {number}')
            drafts, truth, api, latency = {}, {}, {}, {}
            for model, info in models.items():
                d = Draft(**info['draft'])
                if (not isinstance(d.code, str) or d.valid and not d.compile_ok
                        or any(type(b) is not bool for b in (d.valid, d.compile_ok, d.truncated))
                        or any(type(t) is not int or t < 0 for t in
                               (d.prompt_tokens, d.output_tokens, d.reasoning_tokens))):
                    raise ValueError(f'Invalid public draft at row {number}')
                drafts[model], truth[model], api[model] = d, info['passed'], info['usd']
                if info.get('latency_ms') is not None:
                    latency[model] = info['latency_ms']
            yield Observation(req, drafts, truth, api, latency, record.get('group') or req.prompt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('observations', type=Path)
    parser.add_argument('policy', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--general', action='store_true', help='Train shared Week 15 counterfactual predictors')
    mode.add_argument('--onboard', type=Path, help='Add capability profiles to a frozen general policy')
    args = parser.parse_args()
    rows = list(read_rows(args.observations))
    if not rows:
        parser.error('No calibration observations')
    modes = tuple(rows[0].drafts)
    if args.general:
        from .week15_general import fit_general
        policy = fit_general(rows, modes)
    elif args.onboard:
        from .week15_general import GeneralRouter
        from .week15_learn import profiles
        policy = GeneralRouter.load(args.onboard)
        if set(modes).intersection(policy.modes):
            parser.error('Onboarding requires new model IDs')
        policy.profiles.update(profiles(rows, modes))
    else:
        policy = fit(rows, modes)
    args.policy.parent.mkdir(parents=True, exist_ok=True)
    policy.save(args.policy)
    print(f'{len(rows)} draws, {len(policy.modes)} models; wrote {args.policy}')


if __name__ == '__main__':
    main()
