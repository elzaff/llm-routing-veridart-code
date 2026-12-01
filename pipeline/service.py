"""OpenAI-compatible routing service.

``/route`` returns the routing decision. ``/v1/chat/completions`` can either
return a decision-only stub or proxy the selected model when a backend is
configured.
"""

from __future__ import annotations

import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict

from .backends import ModelBackend
from .config import load_experiment, load_models
from .cost import compute_cost
from .execution import compile_candidate, evaluate_candidate
from .prompts import estimate_tokens, extract_code
from .router import KNNRouter, RoutingDecision, RoutingTable, build_embedder
from .schema import ModelSpec, Task
from .week9_veridart import _code_ast_sig, _parse_crux_literal


class RouteOptions(BaseModel):
    task_type: str | None = None
    max_cost: float | None = None
    max_latency_ms: float | None = None
    allowed_models: list[str] | None = None
    cascade: bool = False
    dart: bool = False
    sample_tests: list[str] | None = None
    fallback_model: str | None = None


class RouteRequest(BaseModel):
    prompt: str
    task_id: str | None = None
    dataset: str = "live"
    task_type: str | None = None
    max_cost: float | None = None
    max_latency_ms: float | None = None
    allowed_models: list[str] | None = None


class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[Message]
    temperature: float = 0.2
    top_p: float = 0.95
    max_tokens: int = 1024
    stream: bool = False
    router: RouteOptions | None = None


def decision_payload(decision: RoutingDecision) -> dict[str, Any]:
    return {
        "selected_model": decision.selected.model_id if decision.selected else None,
        "reason": decision.reason,
        "ambiguous": decision.ambiguous,
        "predictions": [prediction.to_dict() for prediction in decision.predictions],
    }


def build_router_from_aggregate(
    aggregate_path: str | Path,
    embedder_name: str = "tfidf",
    k: int = 5,
    kappa: float = 4.0,
    tau: float = 0.75,
    margin: float = 0.05,
    models: list[ModelSpec] | None = None,
) -> KNNRouter:
    aggregate = pd.read_csv(aggregate_path)
    table = RoutingTable.from_dataframe(
        aggregate, embedder=build_embedder(embedder_name)
    )
    return KNNRouter(table, k=k, kappa=kappa, tau=tau, margin=margin, models=models)


def _format_messages(messages: list[Message]) -> tuple[str, str]:
    """Return (routing_query, full_prompt_with_history) preserving multi-turn context."""
    if not messages:
        return "", ""
    user_msgs = [m.content for m in messages if m.role == "user"]
    routing_query = user_msgs[-1] if user_msgs else messages[-1].content
    if len(messages) == 1:
        return routing_query, messages[0].content
    history = "\n".join(f"[{m.role.upper()}]: {m.content}" for m in messages)
    return routing_query, history


def _live_task(prompt: str, request: RouteRequest | ChatCompletionRequest) -> Task:
    options = request.router if isinstance(request, ChatCompletionRequest) else request
    task_type = options.task_type if options is not None else None
    sample_tests = list(options.sample_tests) if isinstance(options, RouteOptions) and options.sample_tests else []
    task_id = getattr(request, "task_id", None) or f"live-{uuid.uuid4().hex[:12]}"
    return Task(
        task_id=task_id,
        dataset=getattr(request, "dataset", "live"),
        task_type=task_type or "",
        prompt=prompt,
        description=prompt,
        sample_tests=sample_tests,
        tests=sample_tests,
    )


def _draft_passes(task: Task, text: str) -> bool:
    if task.sample_tests:
        res = evaluate_candidate(task, text, timeout_seconds=5.0)
        return bool(res.compile_ok and res.sample_tests_ok)
    if task.task_type == "code_reasoning":
        ok_lit, _ = _parse_crux_literal(text)
        return ok_lit
    code = extract_code(text)
    if not code.strip():
        return False
    ok_cmp, _ = compile_candidate(code)
    return bool(ok_cmp)


def _draft_signature(task: Task, text: str) -> str:
    if task.task_type == "code_reasoning":
        ok, sig = _parse_crux_literal(text)
        return sig if ok else ""
    ok, sig, _, _ = _code_ast_sig(extract_code(text))
    return sig if ok else ""


def create_app(
    router: KNNRouter,
    models: list[ModelSpec],
    backend: ModelBackend | None = None,
    proxy: bool = False,
    api_key: str | None = None,
) -> FastAPI:
    app = FastAPI(title="LLM Routing Service", version="0.2.0")
    model_map = {model.model_id: model for model in models}
    metrics_state: dict[str, Any] = {
        "requests": 0,
        "cascades": 0,
        "escalations": 0,
        "total_latency_ms": 0.0,
        "total_cost_usd": 0.0,
        "model_counts": {},
    }
    # Bearer token from ROUTER_API_KEY; unset means open (local use only).
    expected = api_key if api_key is not None else os.environ.get("ROUTER_API_KEY", "")

    def require_key(authorization: str | None = Header(default=None)) -> None:
        if not expected:
            return
        token = (authorization or "").removeprefix("Bearer ").strip()
        if not secrets.compare_digest(token.encode(), expected.encode()):
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "models": sorted(model_map), "proxy": proxy}

    @app.get("/metrics", dependencies=[Depends(require_key)])
    def metrics() -> dict[str, Any]:
        reqs = max(metrics_state["requests"], 1)
        casc = max(metrics_state["cascades"], 1)
        return {
            "requests": metrics_state["requests"],
            "cascades": metrics_state["cascades"],
            "escalations": metrics_state["escalations"],
            "escalation_rate": metrics_state["escalations"] / casc if metrics_state["cascades"] else 0.0,
            "mean_latency_ms": metrics_state["total_latency_ms"] / reqs if metrics_state["requests"] else 0.0,
            "total_cost_usd": metrics_state["total_cost_usd"],
            "model_counts": dict(metrics_state["model_counts"]),
        }

    @app.post("/route", dependencies=[Depends(require_key)])
    def route(request: RouteRequest) -> dict[str, Any]:
        task = _live_task(request.prompt, request)
        decision = router.predict(
            task,
            allowed_models=request.allowed_models,
            max_cost=request.max_cost,
            max_latency_ms=request.max_latency_ms,
        )
        if decision.selected is None:
            raise HTTPException(status_code=503, detail="no eligible model")
        return {"task_id": task.task_id, **decision_payload(decision)}

    @app.post("/v1/chat/completions", dependencies=[Depends(require_key)])
    def chat_completions(request: ChatCompletionRequest) -> dict[str, Any]:
        started = time.perf_counter()
        routing_query, full_prompt = _format_messages(request.messages)
        options = request.router or RouteOptions()
        task = _live_task(routing_query, request)
        decision = router.predict(
            task,
            allowed_models=options.allowed_models,
            max_cost=options.max_cost,
            max_latency_ms=options.max_latency_ms,
        )
        if decision.selected is None:
            raise HTTPException(status_code=503, detail="no eligible model")
        selected_id = decision.selected.model_id
        model = model_map.get(selected_id)
        if model is None:
            raise HTTPException(
                status_code=500, detail=f"unknown selected model: {selected_id}"
            )

        content = ""
        prompt_tokens = 0
        output_tokens = 0
        total_cost_usd = 0.0
        escalated = False
        cascade_mode = "dart" if options.dart else ("cascade" if options.cascade else "direct")
        final_model_id = selected_id
        drafts_used = 0

        if proxy:
            if backend is None:
                raise HTTPException(
                    status_code=503, detail="proxy requested without backend"
                )
            gen0 = backend.generate(
                task,
                model,
                full_prompt,
                temperature=request.temperature,
                top_p=request.top_p,
                max_tokens=request.max_tokens,
                seed=None,
                run_id=0,
            )
            drafts_used += 1
            content = gen0.text
            prompt_tokens += gen0.prompt_tokens
            output_tokens += gen0.output_tokens
            total_cost_usd += compute_cost(
                model, gen0.prompt_tokens, gen0.output_tokens, gen0.reasoning_tokens,
                gen0.ttft_ms, gen0.total_latency_ms,
            ).total_usd

            if options.cascade or options.dart:
                metrics_state["cascades"] += 1
                verified = _draft_passes(task, gen0.text)
                if options.dart and verified:
                    gen1 = backend.generate(
                        task,
                        model,
                        full_prompt,
                        temperature=request.temperature,
                        top_p=request.top_p,
                        max_tokens=request.max_tokens,
                        seed=None,
                        run_id=1,
                    )
                    drafts_used += 1
                    prompt_tokens += gen1.prompt_tokens
                    output_tokens += gen1.output_tokens
                    total_cost_usd += compute_cost(
                        model, gen1.prompt_tokens, gen1.output_tokens, gen1.reasoning_tokens,
                        gen1.ttft_ms, gen1.total_latency_ms,
                    ).total_usd
                    sig0 = _draft_signature(task, gen0.text)
                    sig1 = _draft_signature(task, gen1.text)
                    verified = _draft_passes(task, gen1.text) and bool(sig0) and (sig0 == sig1)

                if not verified:
                    fallback_id = options.fallback_model
                    if not fallback_id and decision.predictions:
                        strongest_pred = max(decision.predictions, key=lambda p: p.predicted_quality)
                        fallback_id = strongest_pred.model_id
                    if fallback_id and fallback_id != selected_id and fallback_id in model_map:
                        fb_model = model_map[fallback_id]
                        gen_fb = backend.generate(
                            task,
                            fb_model,
                            full_prompt,
                            temperature=request.temperature,
                            top_p=request.top_p,
                            max_tokens=request.max_tokens,
                            seed=None,
                            run_id=2,
                        )
                        drafts_used += 1
                        content = gen_fb.text
                        prompt_tokens += gen_fb.prompt_tokens
                        output_tokens += gen_fb.output_tokens
                        total_cost_usd += compute_cost(
                            fb_model, gen_fb.prompt_tokens, gen_fb.output_tokens, gen_fb.reasoning_tokens,
                            gen_fb.ttft_ms, gen_fb.total_latency_ms,
                        ).total_usd
                        escalated = True
                        final_model_id = fallback_id
                        metrics_state["escalations"] += 1
        else:
            prompt_tokens = estimate_tokens(full_prompt)
            output_tokens = 0

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        metrics_state["requests"] += 1
        metrics_state["total_latency_ms"] += elapsed_ms
        metrics_state["total_cost_usd"] += total_cost_usd
        metrics_state["model_counts"][final_model_id] = metrics_state["model_counts"].get(final_model_id, 0) + 1

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": final_model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": prompt_tokens + output_tokens,
            },
            "router": {
                **decision_payload(decision),
                "final_model": final_model_id,
                "cascade_mode": cascade_mode,
                "escalated": escalated,
                "drafts_used": drafts_used,
                "actual_cost_usd": total_cost_usd,
                "predicted_quality": decision.selected.predicted_quality,
                "predicted_cost_usd": decision.selected.predicted_cost,
            },
        }

    return app


def app_from_files(
    aggregate_path: str | Path,
    models_path: str | Path,
    config_path: str | Path | None = None,
    backend: ModelBackend | None = None,
    proxy: bool = False,
) -> FastAPI:
    config = load_experiment(config_path)
    models = load_models(models_path)
    router = build_router_from_aggregate(
        aggregate_path,
        k=config.k,
        kappa=config.kappa,
        tau=config.tau,
        margin=config.ragu_margin,
        models=models,
    )
    return create_app(router, models, backend=backend, proxy=proxy)
