"""Week 15 non-streaming chat service for numerical loopback model servers."""
from __future__ import annotations

import argparse
import ast
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from ipaddress import ip_address
import math
from pathlib import Path
import textwrap
import time
from typing import TYPE_CHECKING, Annotated, Literal
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import FastAPI, Request as HTTPRequest
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import httpx
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

from .prompts import extract_code
from .week12_policy import Draft, Request
from .week15_general import GeneralDecision, GeneralRouter

if TYPE_CHECKING:
    from .week15_cascade import Cascade
    from .week15_policy import Router


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


ModelID = Annotated[str, Field(min_length=1)]


def _loopback(host: str | None) -> bool:
    try:
        return bool(host and '%' not in host and ip_address(host).is_loopback)
    except ValueError:
        return False


class ThinkingOptions(StrictModel):
    enable_thinking: StrictBool | None = None


class ExtraBody(ThinkingOptions):
    think: StrictBool | None = None
    chat_template_kwargs: ThinkingOptions | None = None
    reasoning_effort: Literal['none', 'minimal', 'low', 'medium', 'high'] | None = None


class Endpoint(StrictModel):
    serving_id: ModelID
    base_url: str
    extra_body: ExtraBody = Field(default_factory=ExtraBody)

    @field_validator('base_url')
    @classmethod
    def local_url(cls, value: str) -> str:
        if any(c.isspace() or ord(c) < 32 or c in '\\%@?#' for c in value):
            raise ValueError('base_url must be a plain HTTP(S) URL on numerical loopback')
        try:
            url = urlsplit(value)
            local = _loopback(url.hostname) and _loopback(httpx.URL(value).host)
        except httpx.InvalidURL as exc:
            raise ValueError('Invalid base_url') from exc
        if url.scheme not in ('http', 'https') or not local or url.port == 0:
            raise ValueError('base_url must be a plain HTTP(S) URL on numerical loopback')
        return value.rstrip('/')


class ServingConfig(StrictModel):
    models: dict[ModelID, Endpoint] = Field(min_length=1)


class Message(StrictModel):
    role: Literal['system', 'developer', 'user', 'assistant']
    content: str


class RouteOptions(StrictModel):
    allowed_models: list[ModelID] | None = Field(default=None, min_length=1)


class ChatRequest(StrictModel):
    model: ModelID
    messages: list[Message] = Field(min_length=1)
    stream: StrictBool = False
    n: int = Field(default=1, ge=1, le=1)
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0, le=2, allow_inf_nan=False)
    top_p: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    router: RouteOptions | None = None

    @model_validator(mode='after')
    def supported(self) -> ChatRequest:
        if self.stream:
            raise ValueError('Streaming is not supported')
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            raise ValueError('Use max_tokens or max_completion_tokens, not both')
        if not self.routing_prompt.strip():
            raise ValueError('The last user message must contain text')
        return self

    @property
    def routing_prompt(self) -> str:
        return next((m.content for m in reversed(self.messages) if m.role == 'user'), '')


FinishReason = Literal['stop', 'length', 'content_filter']


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    finish_reason: FinishReason
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int = 0

    def draft(self) -> Draft:
        code = extract_code(self.text)
        try:
            tree = ast.parse(textwrap.dedent(code))
            compile(tree, '<draft>', 'exec', dont_inherit=True)  # Never execute it.
            valid = bool(tree.body)
        except (SyntaxError, ValueError, RecursionError):
            valid = False
        return Draft(code, valid, valid, self.finish_reason == 'length',
                     self.prompt_tokens, self.completion_tokens, self.reasoning_tokens)


def _decode(data: dict) -> Completion:
    (choice,) = data['choices']
    message = choice['message']
    reason = choice['finish_reason']
    text = message['content']
    if (reason not in ('stop', 'length', 'content_filter') or message['role'] != 'assistant'
            or message.get('tool_calls') or message.get('function_call')):
        raise ValueError('Unsupported upstream completion')
    if text is None and reason != 'stop':
        text = ''
    if not isinstance(text, str):
        raise ValueError('Missing upstream completion text')
    usage = data['usage']
    prompt = usage['prompt_tokens']
    completion = usage['completion_tokens']
    details = usage.get('completion_tokens_details')
    reasoning = details.get('reasoning_tokens', 0) if details is not None else 0
    if (any(type(n) is not int or n < 0 for n in (prompt, completion, reasoning))
            or reasoning > completion):
        raise ValueError('Invalid upstream token counts')
    return Completion(text, reason, prompt, completion, reasoning)


def generate_local(endpoint: Endpoint, request: ChatRequest, *, timeout: float = 120) -> Completion:
    body = endpoint.extra_body.model_dump(exclude_none=True)
    body.update(model=endpoint.serving_id, stream=False, n=1,
                messages=[m.model_dump() for m in request.messages])
    for key in ('temperature', 'top_p'):
        if (value := getattr(request, key)) is not None:
            body[key] = value
    if (limit := request.max_completion_tokens or request.max_tokens) is not None:
        body['max_tokens'] = limit
    # Fresh client prevents cookies from one local server call reaching another.
    with httpx.Client(trust_env=False, follow_redirects=False, timeout=timeout) as client:
        response = client.post(f'{endpoint.base_url}/chat/completions', json=body)
        response.raise_for_status()
        try:
            return _decode(response.json())
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise httpx.DecodingError('Unusable local completion') from exc


def _error(status: int, message: str, param: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={'error': {
        'message': message, 'param': param, 'code': None,
        'type': 'invalid_request_error' if status < 500 else 'server_error',
    }})


def _usage(prompt: int, completion: int, reasoning: int) -> dict:
    return {'prompt_tokens': prompt, 'completion_tokens': completion,
            'total_tokens': prompt + completion,
            'completion_tokens_details': {'reasoning_tokens': reasoning}}


def create_app(router: Router | GeneralRouter | Cascade, config: ServingConfig, *,
               generate: Callable[[Endpoint, ChatRequest], Completion] = generate_local) -> FastAPI:
    if 'router' in config.models or config.models.keys() - set(router.modes):
        raise ValueError('Configured model IDs must be policy modes; router is reserved')
    models = config.models
    configured = tuple(m for m in router.modes if m in models)
    app = FastAPI(title='Week 15 local routing', docs_url=None, redoc_url=None, openapi_url=None,
                  redirect_slashes=False)

    @app.middleware('http')
    async def local_requests(request: HTTPRequest, call_next):
        # Reject browser DNS rebinding and cross-origin simple POSTs to localhost.
        try:
            local_host = _loopback(request.url.hostname)
        except ValueError:
            local_host = False
        if not local_host:
            return _error(400, 'Host must be a numerical loopback address')
        if request.method == 'POST':
            content_type = request.headers.get('content-type', '').split(';', 1)[0].strip().lower()
            if content_type != 'application/json':
                return _error(415, 'Content-Type must be application/json')
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: HTTPRequest, exc: RequestValidationError) -> JSONResponse:
        error = exc.errors()[0]
        param = '.'.join(map(str, error['loc'][1:])) or None
        return _error(400, error['msg'], param)

    @app.get('/health')
    def health():
        return {'status': 'ok'}

    @app.get('/v1/models')
    def list_models():
        return {'object': 'list', 'data': [
            {'id': model, 'object': 'model', 'created': 0, 'owned_by': 'local'}
            for model in ('router', *configured)
        ]}

    @app.post('/v1/chat/completions')
    def chat(request: ChatRequest):
        requested = request.model
        if requested != 'router' and requested not in models:
            return _error(404, 'Unknown configured model', 'model')
        restriction = request.router.allowed_models if request.router else None
        allowed = configured
        if restriction is not None:
            restricted = set(restriction)
            if len(restricted) != len(restriction) or restricted - models.keys():
                return _error(400, 'Allowed models must be distinct configured model IDs',
                              'router.allowed_models')
            allowed = tuple(m for m in configured if m in restricted)
        if requested != 'router':
            if requested not in allowed:
                return _error(400, 'Requested model is not allowed', 'router.allowed_models')
            allowed = (requested,)

        results: dict[str, Completion] = {}

        def get(model: str) -> Draft:
            if model not in allowed or model in results or len(results) >= 2:
                raise RuntimeError('Policy violated local call constraints')
            answer = generate(models[model], request)
            results[model] = answer
            return answer.draft()

        try:
            decision = router.route(Request.parse(request.routing_prompt, False), get, allowed=allowed)
        except httpx.TimeoutException:
            return _error(504, 'Local model timed out')
        except httpx.HTTPError:
            return _error(502, 'Local model returned no usable completion or token accounting')

        if (tuple(results) != ((decision.first, decision.second) if decision.second else (decision.first,))
                or decision.returned not in results):
            raise RuntimeError('Policy trace does not match local calls')
        answer = results[decision.returned]
        calls = [{'model': model, 'serving_id': models[model].serving_id,
                  'usage': _usage(result.prompt_tokens, result.completion_tokens, result.reasoning_tokens)}
                 for model, result in results.items()]
        confidence = {}
        if isinstance(decision, GeneralDecision):
            confidence = dict(ood=decision.ood, certain=decision.certain, repair=decision.repair,
                              harm=decision.harm, distance=decision.distance, second_risk=decision.second_risk)
        return {'id': f'chatcmpl-{uuid4().hex}', 'object': 'chat.completion',
                'created': int(time.time()), 'model': decision.returned,
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': answer.text},
                             'finish_reason': answer.finish_reason}],
                'usage': _usage(sum(r.prompt_tokens for r in results.values()),
                                sum(r.completion_tokens for r in results.values()),
                                sum(r.reasoning_tokens for r in results.values())),
                'router': {'requested': requested, 'first': decision.first, 'second': decision.second,
                           'returned': decision.returned, 'risk': decision.risk, 'gain': decision.gain,
                           'reason': decision.reason, 'drafts_used': len(results), 'calls': calls, **confidence}}

    return app


def main() -> None:
    import uvicorn

    from .week15_policy import Router

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--policy', type=Path)
    source.add_argument('--cascade', action='store_true', help='Use the training-free Week 15 Qwen cascade')
    source.add_argument('--anchor', action='store_true', help='Keep 8B Thinking as the default for code')
    source.add_argument('--guarded', action='store_true', help='Start with 8B Thinking even on forward traces')
    source.add_argument('--economy', action='store_true', help='Try small Qwen models first on checkable code')
    source.add_argument('--reviewed', action='store_true', help='Economy with additional contract checks')
    parser.add_argument('--general', action='store_true', help='Load a Week 15 generalization profile')
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--timeout', type=float, default=120, help='Upstream timeout in seconds')
    args = parser.parse_args()
    if args.general and not args.policy:
        parser.error('--general requires --policy')
    if not _loopback(args.host):
        parser.error('--host must be a numerical loopback address')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be finite and positive')
    try:
        config = ServingConfig.model_validate_json(args.config.read_bytes())
        if args.reviewed:
            from .week15_reviewed import Reviewed
            policy = Reviewed()
        elif args.economy:
            from .week15_economy import Economy
            policy = Economy()
        elif args.guarded:
            from .week15_guarded import Guarded
            policy = Guarded()
        elif args.anchor:
            from .week15_anchor import Anchor
            policy = Anchor()
        elif args.cascade:
            from .week15_cascade import Cascade
            policy = Cascade()
        else:
            policy = GeneralRouter.load(args.policy) if args.general else Router.load(args.policy)
        app = create_app(policy, config,
                         generate=partial(generate_local, timeout=args.timeout))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    uvicorn.run(app, host=args.host, port=args.port, proxy_headers=False)


if __name__ == '__main__':
    main()
