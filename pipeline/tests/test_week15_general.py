from dataclasses import asdict, replace
import json
from math import log
import sys

import pytest
from fastapi.testclient import TestClient

from pipeline import week15_calibrate
from pipeline.week12_policy import Draft, Request
from pipeline.week15_general import GeneralRouter, fit_general, prompt_vector
from pipeline.week15_learn import partitions, profiles
from pipeline.week15_policy import Observation
from pipeline.week15_service import Completion, ServingConfig, create_app


REQ = Request.parse('Write code returning the count.', False)
VALID = Draft('count = 1', True, True, False, 12, 4, 0)
BROKEN = Draft('count = (', False, False, True, 12, 4, 0)


def _head(p):
    return dict(bias=log(p/(1-p)), trees=[], slope=1., offset=0.)


def _policy(fix=.9, loss=.05, risk=.95):
    training = [Observation(REQ, {'base': VALID, 'other': VALID}, {'base': 1, 'other': 0},
                            {'base': .0002, 'other': .001})]
    heads = dict(risk=_head(risk), repair=_head(fix), harm=_head(loss))
    return GeneralRouter(profiles(training, ('base', 'other')), heads,
                         {'unknown': [list(prompt_vector(REQ)), [1.]*6]}, .8, 2.)


def test_negative_net_or_uncertainty_never_buys_an_unseen_draft():
    for router, reason in [(_policy(.2, .5), 'nonpositive_gain'), (_policy(.5, .5), 'nonpositive_gain'),
                           (_policy(.5001, .4999), 'nonpositive_gain'), (_policy(risk=.5), 'uncertain_stop'),
                           (_policy(risk=.02), 'confident_stop')]:
        decision = router.route(REQ, {'base': VALID}.__getitem__)
        assert decision.reason == reason and decision.returned == 'base' and not decision.second


def test_shift_refuses_soft_switch_but_public_error_gets_one_retry():
    other = Request.parse('def count(items):', True)
    router = _policy()
    declined = router.route(other, {'base': VALID}.__getitem__)
    assert declined.ood and declined.distance is None and declined.reason == 'ood_stop'
    assert router.route(Request.parse('x'*5000, False), {'base': VALID}.__getitem__).ood
    calls = []

    def get(name):
        calls.append(name)
        return BROKEN if name == 'base' else VALID

    answer = router.route(other, get)
    assert answer.reason == 'public_fallback' and answer.returned == 'other' and calls == ['base', 'other']
    assert router.route(REQ, get, allowed=('base',)).returned == 'base'
    with pytest.raises(ValueError):
        router.route(REQ, get, allowed=(), first_model='base')


def test_equal_quality_drafts_need_a_real_risk_improvement():
    router = _policy()
    choice = router.route(REQ, {'base': VALID, 'other': VALID}.__getitem__)
    assert choice.gain > 0 and choice.second == 'other' and choice.returned == 'base'
    assert choice.gain == pytest.approx(choice.repair-choice.harm-.001)
    assert router.route(REQ, {'base': BROKEN, 'other': VALID}.__getitem__).returned == 'other'


def test_group_partitions_and_model_holdout_do_not_leak_labels(tmp_path):
    pytest.importorskip('lightgbm')
    modes = ('left', 'right', 'onboarded')
    data = [Observation(Request.parse(f'Compute {i}', False),
                        {m: VALID if (i+j)%2 else BROKEN for j, m in enumerate(modes)},
                        {m: (i+j)%2 for j, m in enumerate(modes)}, dict.fromkeys(modes, .001), group=f'g{i//2}')
            for i in range(48)]
    parts = partitions(data)
    assert sum(len({c.group for c in block}) for block in parts) == 24
    original = fit_general(data, modes, held_model='onboarded')
    flipped = [replace(c, truth={**c.truth, 'onboarded': 0}) for c in data]
    changed = fit_general(flipped, modes, held_model='onboarded')
    assert original.heads == changed.heads and original.risk_cut == changed.risk_cut
    assert original.profiles['onboarded'] != changed.profiles['onboarded']
    path = tmp_path / 'router.json'
    original.save(path)
    assert 'Compute ' not in path.read_text()
    loaded = GeneralRouter.load(path)
    assert loaded.route(REQ, data[0].drafts.__getitem__) == original.route(REQ, data[0].drafts.__getitem__)


def test_onboard_preserves_frozen_heads_and_api_reports_real_usage(tmp_path, monkeypatch):
    model = _policy()
    source, out, obs = (tmp_path / n for n in ('old.json', 'new.json', 'cal.jsonl'))
    model.save(source)
    obs.write_text(json.dumps(dict(prompt=REQ.prompt, has_tests=False,
                                  models={'third': dict(draft=asdict(VALID), passed=True, usd=.01, latency_ms=200)}))+'\n')
    monkeypatch.setattr(sys, 'argv', ['calibrate', str(obs), str(out), '--onboard', str(source)])
    week15_calibrate.main()
    router = GeneralRouter.load(out)
    assert router.heads == model.heads and router.profiles['third']['unknown'][0] == 1
    cfg = ServingConfig(models={m: dict(base_url='http://127.0.0.1:5000/v1', serving_id=m) for m in router.modes})

    def generate(endpoint, query):
        text = 'count = (' if endpoint.serving_id == 'base' else 'count = 23'
        return Completion(text, 'stop', 12, 4)

    with TestClient(create_app(router, cfg, generate=generate), base_url='http://127.0.0.1') as client:
        response = client.post('/v1/chat/completions', json={'model': 'router', 'router': {'allowed_models': ['base', 'other']},
                                                             'messages': [{'role': 'user', 'content': REQ.prompt}]})
        data = response.json()
        assert data['choices'][0]['message']['content'] == 'count = 23'
        assert data['usage']['total_tokens'] == 32 and data['model'] == 'other'
        assert data['router']['certain'] and data['router']['repair'] > data['router']['harm']
