import pytest
from fastapi.testclient import TestClient

from pipeline.week12_policy import Draft, EXPERT, FAST, THINK, Request
from pipeline.week15_cascade import Cascade
from pipeline.week15_service import Completion, ServingConfig, create_app


def draft(code, *, cut=False, valid=True):
    return Draft(code, valid, True, cut, 20, 40, 0)


def test_cut_prefers_direct_and_does_not_accept_a_second_empty_answer():
    req = Request('class Solution: implement a method', 'program', True)
    replies = {EXPERT: draft('', cut=True), FAST: draft('class Solution: pass')}
    assert Cascade().route(req, replies.__getitem__).returned == FAST
    replies[FAST] = draft('  ')
    assert Cascade().route(req, replies.__getitem__).returned == EXPERT
    assert Cascade().route(req, replies.__getitem__, allowed=[EXPERT]).second == ''
    with pytest.raises(ValueError):
        Cascade().route(req, replies.__getitem__, allowed=[])


def test_public_failure_only_swaps_to_passing_purchase():
    req = Request('def total(x):', 'function', True)
    receipts = []

    def get(mode):
        receipts.append(mode)
        return draft('def total(x): return 3', valid=False)

    assert Cascade().route(req, get).returned == THINK
    assert receipts == [THINK, EXPERT]


def test_public_empty_boundary_guard_and_verbatim_http_response():
    prompt = 'Extract the final len(pattern) items. Empty pattern gives an empty list.\ndef tail(items, pattern):'
    unsafe = 'def tail(items, pattern):\n    return items[-len(pattern):]'
    safe = 'def tail(items, pattern):\n    return items[-len(pattern):] if pattern else []'
    req = Request.parse(prompt, False)
    assert not Cascade().route(req, lambda _: draft(safe)).second
    assert not Cascade().route(Request.parse('def tail(items, pattern):', False), lambda _: draft(unsafe)).second
    config = ServingConfig.model_validate({'models': {m: {'serving_id': m, 'base_url': 'http://127.0.0.1:8080'}
                                                      for m in (EXPERT, THINK)}})
    answer = '```python\n' + safe + '\n```'

    def generate(endpoint, request):
        return Completion(answer if endpoint.serving_id == THINK else unsafe, 'stop', 10, 12)

    with TestClient(create_app(Cascade(), config, generate=generate), base_url='http://127.0.0.1') as client:
        data = client.post('/v1/chat/completions', json={'model':'router', 'messages':[{'role':'user','content':prompt}]}).json()
        assert data['choices'][0]['message']['content'] == answer
        assert data['router']['reason'] == 'negative_zero_slice'
        assert data['usage']['total_tokens'] == 44
