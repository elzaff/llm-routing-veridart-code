import pytest
from fastapi.testclient import TestClient

from pipeline.week12_policy import Draft, EXPERT, FAST, THINK, Request
from pipeline.week15_anchor import Anchor
from pipeline.week15_guarded import Guarded
from pipeline.week15_service import Completion, ServingConfig, create_app


def draft(code, *, cut=False, valid=True):
    return Draft(code, valid, True, cut, 20, 40, 0)


def test_public_success_does_not_downgrade_a_function():
    request = Request.parse('def normalize(s):', True)
    assert Anchor().route(request, {EXPERT: draft('def normalize(s): return s')}.__getitem__).returned == EXPERT
    with pytest.raises(ValueError):
        Anchor().route(request, {}.__getitem__, allowed=[])


def test_missing_specialist_and_two_flagged_drafts():
    request = Request.parse('Read stdin; print the answer.', True)
    calls = []

    def get(mode):
        calls.append(mode)
        return draft('', cut=True) if mode == EXPERT else draft('print(2)', valid=False)

    outcome = Anchor().route(request, get, allowed=(EXPERT, FAST))
    assert calls == [EXPERT, FAST] and outcome.returned == EXPERT
    assert Anchor().route(request, get, allowed=(FAST,)).returned == FAST


def test_inverse_switch_requires_a_clean_challenger():
    request = Request.parse('Find arguments for which the function below returns 6. f takes 1 argument(s). '
                            'Answer as ARGS = <value>.\n```python\ndef f(x): return x + 1\n```', False)
    options = {EXPERT: draft('ARGS = 6'), THINK: draft('ARGS = 5')}
    assert Anchor().route(request, options.__getitem__).returned == THINK
    options[THINK] = draft('ARGS = 7')
    assert Anchor().route(request, options.__getitem__).returned == EXPERT


def test_guarded_forward_trace_does_not_consult_specialist_without_a_contradiction():
    req = Request.parse('Predict the exact value returned by f(3). ANSWER = <value>\n'
                        '```python\ndef f(x): return [x]\n```', False)
    clean = draft('ANSWER = [3]')
    bad = draft('ANSWER = 3')
    assert Guarded().route(req, {EXPERT: clean}.__getitem__).returned == EXPERT
    assert Guarded().route(req, {THINK: clean}.__getitem__, allowed=(THINK,)).returned == THINK
    assert Guarded().route(req, {EXPERT: bad, THINK: clean}.__getitem__).returned == THINK
    assert Guarded().route(req, {EXPERT: bad, THINK: bad}.__getitem__).returned == EXPERT


def test_forward_chat_obeys_allowlist_and_bills_both_completions():
    prompt = ('Predict the exact value returned by f(4). Do not call f. ANSWER = <value>\n'
              '```python\ndef f(x): return [x, x]\n```')
    config = ServingConfig.model_validate({'models': {
        m: {'serving_id': m, 'base_url': 'http://127.0.0.1:8080'} for m in (EXPERT, THINK)}})
    answer = '```python\nANSWER = [4, 4]\n```'

    def generate(endpoint, request):
        return Completion(answer if endpoint.serving_id == EXPERT else 'ANSWER = 4', 'stop', 10, 8)

    with TestClient(create_app(Anchor(), config, generate=generate), base_url='http://127.0.0.1') as client:
        body = {'model': 'router', 'messages': [{'role': 'user', 'content': prompt}]}
        result = client.post('/v1/chat/completions', json=body).json()
        assert result['choices'][0]['message']['content'] == answer
        assert [r['model'] for r in result['router']['calls']] == [THINK, EXPERT]
        assert result['usage']['total_tokens'] == 36
        body['router'] = {'allowed_models': [EXPERT]}
        limited = client.post('/v1/chat/completions', json=body).json()
        assert limited['model'] == EXPERT and limited['usage']['total_tokens'] == 18
