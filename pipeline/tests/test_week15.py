import json
from dataclasses import asdict, replace

import pytest

from pipeline.week12_policy import Draft, Request
from pipeline.week15_calibrate import read_rows
from pipeline.week15_examples import contradicts_example
from pipeline.week15_policy import Observation, Router, fit


REQUEST = Request.parse('Write Python code', False)
GOOD = Draft('print(2)', True, True, False, 20, 6, 0)
BAD = Draft('print(', False, False, True, 20, 3, 0)


def sample(a, b, c):
    drafts = dict(zip(('tiny', 'medium', 'large'), (a, b, c)))
    return Observation(REQUEST, drafts, {m: int(d.valid) for m, d in drafts.items()},
                       {'tiny': 0.0001, 'medium': 0.0007, 'large': 0.004})


def test_complementarity_beats_marginal_leader_and_bills_only_real_purchases(tmp_path):
    # medium is stronger alone but only large can cover tiny's mistakes.
    train = [sample(GOOD, GOOD, BAD)] * 8 + [sample(BAD, BAD, GOOD)] * 4
    router = fit(train, ('tiny', 'medium', 'large'))
    policy = tmp_path / 'router.json'
    router.save(policy)
    loaded = Router.load(policy)
    calls = []

    def get(m):
        calls.append(m)
        return train[-1].drafts[m]

    choice = loaded.route(REQUEST, get)
    assert calls == ['tiny', 'large']
    assert choice.returned == 'large' and choice.risk > 0.9
    calls.clear()
    pinned = loaded.route(REQUEST, get, allowed=('medium',))
    assert calls == ['medium'] and pinned.returned == 'medium'
    with pytest.raises(ValueError):
        loaded.route(REQUEST, get, allowed=())
    with pytest.raises(ValueError):
        loaded.route(REQUEST, get, allowed=('unconfigured',))
    assert calls == ['medium']


def test_valid_first_never_reads_an_unpaid_draft_and_ties_keep_first():
    router = fit([sample(GOOD, GOOD, GOOD)] * 8, ('tiny', 'medium', 'large'))
    selected = router.route(REQUEST, {'tiny': GOOD}.__getitem__)
    assert selected.first == selected.returned == 'tiny' and not selected.second
    failed = router.route(REQUEST, lambda _: BAD)
    assert failed.first != failed.second and failed.returned == failed.first


def test_calibration_uses_new_model_names_without_storing_prompt_or_source(tmp_path):
    source = tmp_path / 'calibration.jsonl'
    models = {'local-x': dict(draft=asdict(BAD), passed=False, usd=0),
              'local-y': dict(draft=asdict(GOOD), passed=True, usd=0)}
    line = dict(prompt='user-provided confidential question', has_tests=False, models=models)
    source.write_text(json.dumps(line) + '\n', encoding='utf8')
    router = fit(read_rows(source), tuple(models))
    assert router.route(REQUEST, {'local-y': GOOD}.__getitem__).returned == 'local-y'
    artifact = tmp_path / 'router.json'
    router.save(artifact)
    contents = artifact.read_text(encoding='utf8')
    assert line['prompt'] not in contents and GOOD.code not in contents
    del models['local-x']
    with source.open('a', encoding='utf8') as f:
        f.write(json.dumps(line) + '\n')
    with pytest.raises(ValueError, match='Inconsistent'):
        list(read_rows(source))


def test_public_examples_do_not_execute_expressions_in_prompt():
    prompt = 'Examples:\nadd(2, 3) ➞ 5\nadd(9, 1) == 10\ndef add(x, y):'
    assert contradicts_example(prompt, 'def add(x, y): return x - y')
    assert not contradicts_example(prompt, 'def add(x, y): return x + y')
    assert not contradicts_example('Do not run code.\n' + prompt, 'def add(x, y): return 0')
    assert not contradicts_example('add(2**8, 1) == 257\ndef add(x, y):', 'def add(x, y): return 0')


def test_small_sample_anchor_can_be_overridden_by_allowed_models():
    router = replace(fit([sample(GOOD, GOOD, GOOD)], ('tiny', 'medium', 'large')),
                     anchors={'unknown': ['medium', 'large']})
    assert router.route(REQUEST, {'medium': GOOD}.__getitem__).first == 'medium'
    choice = router.route(REQUEST, {'tiny': GOOD, 'large': GOOD}.__getitem__, allowed=('tiny', 'large'))
    assert choice.first == 'tiny'


def test_reject_malformed_billing_and_labels():
    draw = sample(GOOD, BAD, GOOD)
    for broken in [replace(draw, truth={'tiny': 2}), replace(draw, api={'tiny': float('nan')}),
                   replace(draw, api={'tiny': -1})]:
        with pytest.raises(ValueError):
            fit([broken], ('tiny',))
    with pytest.raises(ValueError):
        fit([draw], ('tiny', 'tiny'))
    with pytest.raises(ValueError):
        fit([], ('tiny',))
