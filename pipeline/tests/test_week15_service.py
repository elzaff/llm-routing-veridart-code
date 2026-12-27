import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import httpx
from pydantic import ValidationError
import pytest

from pipeline.week15_service import Completion, Endpoint, ServingConfig, create_app


MESSAGES = [
    {'role': 'system', 'content': 'Return Python.'},
    {'role': 'user', 'content': 'Earlier prompt.'},
    {'role': 'assistant', 'content': 'Earlier answer.'},
    {'role': 'user', 'content': 'Current prompt.'},
]
CHAT = {'model': 'router', 'messages': MESSAGES}
BASE_URL = 'http://127.0.0.1:12345/v1'
CONFIG = ServingConfig.model_validate({'models': {
    'fast': {'serving_id': 'shared', 'base_url': BASE_URL + '/',
             'extra_body': {'chat_template_kwargs': {'enable_thinking': False}}},
    'think': {'serving_id': 'shared', 'base_url': BASE_URL,
              'extra_body': {'chat_template_kwargs': {'enable_thinking': True}}},
}})


class Policy:
    modes = ('fast', 'think', 'unserved')

    def route(self, request, get, *, allowed):
        assert request.prompt == MESSAGES[-1]['content']
        assert request.has_tests is False
        first = allowed[0]
        draft = get(first)
        second = allowed[1] if not draft.valid and len(allowed) > 1 else ''
        returned = second if second and get(second).valid else first
        return SimpleNamespace(first=first, second=second, returned=returned,
                               risk=0.8, gain=0.1, reason='syntax')


def _client(policy=None, *, generate=None, **kwargs):
    options = {'generate': generate} if generate else {}
    app = create_app(policy or Policy(), CONFIG, **options)
    return TestClient(app, base_url='http://127.0.0.1', **kwargs)


def _completion(client, **fields):
    return client.post('/v1/chat/completions', json=CHAT | fields)


def test_shared_endpoint_history_identity_and_total_token_cost(monkeypatch, tmp_path):
    sentinel = tmp_path / 'draft-was-executed'
    chosen = f'```python\nopen({str(sentinel)!r}, "w").close()\n```'
    sent = []
    real_client = httpx.Client

    def upstream(request):
        body = json.loads(request.content)
        thinking = body['chat_template_kwargs']['enable_thinking']
        sent.append(thinking)
        assert str(request.url) == BASE_URL + '/chat/completions'
        assert 'authorization' not in request.headers and 'cookie' not in request.headers
        assert body == {
            'model': 'shared', 'messages': MESSAGES, 'max_tokens': 20, 'temperature': 0,
            'n': 1, 'stream': False, 'chat_template_kwargs': {'enable_thinking': thinking},
        }
        return httpx.Response(200, headers={'set-cookie': 'local=token'}, json={
            'choices': [{'finish_reason': 'length' if thinking else 'stop', 'message': {
                'role': 'assistant', 'content': chosen if thinking else 'return 1',
                'reasoning_content': 'not part of response',
            }}],
            'usage': {'prompt_tokens': 8 if thinking else 6, 'completion_tokens': 5 if thinking else 2,
                      'completion_tokens_details': {'reasoning_tokens': 3 if thinking else 0}},
        })

    def local_client(**kwargs):
        assert kwargs['trust_env'] is False and kwargs['follow_redirects'] is False
        return real_client(transport=httpx.MockTransport(upstream), **kwargs)

    monkeypatch.setattr(httpx, 'Client', local_client)
    client = _client()
    response = client.post('/v1/chat/completions', json=CHAT | {
        'max_completion_tokens': 20, 'temperature': 0,
    }, headers={'Authorization': 'Bearer caller-value', 'Cookie': 'caller=value'})
    assert response.status_code == 200
    body = response.json()
    assert body['id'].startswith('chatcmpl-') and body['object'] == 'chat.completion'
    assert body['model'] == body['router']['returned'] == 'think'
    assert body['choices'] == [{'index': 0, 'message': {'role': 'assistant', 'content': chosen},
                                'finish_reason': 'length'}]
    assert body['usage'] == {'prompt_tokens': 14, 'completion_tokens': 7, 'total_tokens': 21,
                            'completion_tokens_details': {'reasoning_tokens': 3}}
    assert body['router'] | {'calls': []} == {
        'requested': 'router', 'first': 'fast', 'second': 'think', 'returned': 'think',
        'risk': 0.8, 'gain': 0.1, 'reason': 'syntax', 'drafts_used': 2, 'calls': [],
    }
    assert [(call['model'], call['usage']['total_tokens']) for call in body['router']['calls']] == [
        ('fast', 8), ('think', 13),
    ]
    assert sent == [False, True]
    assert not sentinel.exists()


def test_restrictions_do_not_call_unserved_models():
    calls = []

    def generate(endpoint, _):
        calls.append(endpoint.extra_body.chat_template_kwargs.enable_thinking)
        return Completion('return 1', 'stop', 2, 3)

    client = _client(generate=generate)
    assert client.get('/health').json() == {'status': 'ok'}
    assert [entry['id'] for entry in client.get('/v1/models').json()['data']] == ['router', 'fast', 'think']
    assert _completion(client, router={'allowed_models': ['think']}).json()['model'] == 'think'
    pinned = _completion(client, model='fast').json()
    assert pinned['router']['second'] == '' and pinned['model'] == 'fast'
    assert _completion(client, model='unserved').status_code == 404
    assert _completion(client, router={'allowed_models': ['unserved']}).status_code == 400
    assert _completion(client, router={'allowed_models': ['fast', 'fast']}).status_code == 400
    assert _completion(client, model='fast', router={'allowed_models': ['think']}).status_code == 400
    assert calls == [True, False]


@pytest.mark.parametrize('fields', [
    {'stream': True}, {'n': 2}, {'n': True}, {'tools': []}, {'base_url': BASE_URL},
    {'router': {'sample_tests': ['assert run()']}}, {'router': {'allowed_models': []}},
    {'max_tokens': 10, 'max_completion_tokens': 10},
    {'messages': [{'role': 'tool', 'content': 'test'}]},
    {'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'test'}]}]},
    {'messages': [{'role': 'assistant', 'content': 'No user turn'}]},
])
def test_rejects_unsupported_fields_before_purchasing_a_draft(fields):
    def generate(*_):
        pytest.fail('Invalid requests must not call a model')

    response = _completion(_client(generate=generate), **fields)
    assert response.status_code == 400
    assert response.json()['error']['type'] == 'invalid_request_error'


@pytest.mark.parametrize('url', [
    'http://localhost/v1', 'http://0.0.0.0/v1', 'http://2130706433/v1', 'http://[::]/v1',
    'http://127.0.0.1.example.com/v1', 'https://example.com/v1', 'file:///v1',
    'http://127.0.0.1@127.0.0.1/v1', 'http://127.0.0.1/v1?a=b', 'http://127.0.0.1/v1#',
    'http://127.0.0.1:70000/v1', 'http://127.0.0.1\\@example.com/v1',
    'http://[::1%25zone]/v1', 'http://[::1]example.com/v1',
])
def test_endpoint_rejects_unsafe_or_ambiguous_urls(url):
    with pytest.raises(ValidationError):
        Endpoint(serving_id='local', base_url=url)


def test_ipv6_and_extra_body_validation():
    assert Endpoint(serving_id='local', base_url='http://[::1]:1234/v1/').base_url == 'http://[::1]:1234/v1'
    with pytest.raises(ValidationError):
        Endpoint(serving_id='local', base_url=BASE_URL, extra_body={'api_key': 'secret'})


@pytest.mark.parametrize(('kind', 'status'), [('redirect', 502), ('timeout', 504), ('no_usage', 502)])
def test_backend_failure_is_explicit_without_redirect_or_retry(monkeypatch, kind, status):
    calls = []
    real_client = httpx.Client

    def upstream(request):
        calls.append(str(request.url))
        if kind == 'timeout':
            raise httpx.ReadTimeout('timed out', request=request)
        if kind == 'redirect':
            return httpx.Response(307, headers={'Location': 'http://example.com/v1'})
        return httpx.Response(200, json={'choices': [
            {'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'pass'}},
        ]})

    def local_client(**kwargs):
        return real_client(transport=httpx.MockTransport(upstream), **kwargs)

    monkeypatch.setattr(httpx, 'Client', local_client)
    response = _completion(_client())
    assert response.status_code == status
    assert response.json()['error']['type'] == 'server_error'
    assert calls == [BASE_URL + '/chat/completions']


def test_policy_cannot_purchase_a_third_draft_or_repeat_the_same_mode():
    class InvalidPolicy(Policy):
        def route(self, request, get, *, allowed):
            get('fast')
            get('think')
            get('fast')

    calls = []

    def generate(endpoint, _):
        calls.append(endpoint.extra_body.chat_template_kwargs.enable_thinking)
        return Completion('pass', 'stop', 2, 3)

    client = _client(InvalidPolicy(), generate=generate, raise_server_exceptions=False)
    assert _completion(client).status_code == 500
    assert calls == [False, True]


def test_no_remote_host_or_simple_browser_post():
    def generate(*_):
        pytest.fail('Rejected origins must not call a model')

    client = _client(generate=generate)
    assert client.post('/v1/chat/completions', headers={'Host': 'untrusted.example'}, json=CHAT).status_code == 400
    assert client.post('/v1/chat/completions', content=json.dumps(CHAT)).status_code == 415
