"""OpenTelemetry GenAI-style attributes for routing records.

Attribute names follow the OpenTelemetry GenAI semantic conventions where they
exist. Router-specific fields use the ``router.*`` namespace.
"""

from __future__ import annotations

from typing import Any

from .router import RoutingDecision
from .schema import RunRecord, Task


def genai_attributes(record: RunRecord) -> dict[str, Any]:
    return {
        "gen_ai.system": record.hosting,
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": record.model_id,
        "gen_ai.response.model": record.model_id,
        "gen_ai.request.temperature": record.temperature,
        "gen_ai.request.top_p": record.top_p,
        "gen_ai.request.max_tokens": record.max_tokens,
        "gen_ai.usage.input_tokens": record.prompt_tokens,
        "gen_ai.usage.output_tokens": record.output_tokens,
        "gen_ai.usage.reasoning_tokens": record.reasoning_tokens,
        "gen_ai.response.finish_reasons": ["error" if record.error else "stop"],
        "router.task_id": record.task_id,
        "router.dataset": record.dataset,
        "router.task_type": record.task_type,
        "router.split": record.split,
        "router.fold": -1 if record.fold is None else record.fold,
        "router.run_id": record.run_id,
        "router.cost_usd": record.cost_usd,
        "router.cost_source": record.cost_source,
        "router.ttft_ms": record.ttft_ms,
        "router.total_latency_ms": record.total_latency_ms,
        "router.compile_ok": record.compile_ok,
        "router.sample_tests_ok": record.sample_tests_ok,
        "router.full_tests_ok": record.full_tests_ok,
        "router.passed_tests": record.passed_tests,
        "router.total_tests": record.total_tests,
    }


def routing_attributes(task: Task, decision: RoutingDecision) -> dict[str, Any]:
    selected = decision.selected
    attributes: dict[str, Any] = {
        "router.task_id": task.task_id,
        "router.dataset": task.dataset,
        "router.task_type": task.task_type,
        "router.reason": decision.reason,
        "router.candidate_count": len(decision.predictions),
    }
    if selected is not None:
        attributes.update(
            {
                "router.selected_model": selected.model_id,
                "router.predicted_quality": selected.predicted_quality,
                "router.predicted_cost_usd": selected.predicted_cost,
                "router.constraints_ok": selected.constraints_ok,
            }
        )
    return attributes


def emit_run_span(record: RunRecord, tracer_name: str = "llm_routing") -> None:
    try:
        from opentelemetry import trace
    except ImportError:
        return
    tracer = trace.get_tracer(tracer_name)
    with tracer.start_as_current_span("gen_ai.chat") as span:
        for key, value in genai_attributes(record).items():
            span.set_attribute(key, value)


def emit_routing_span(
    task: Task,
    decision: RoutingDecision,
    tracer_name: str = "llm_routing",
) -> None:
    try:
        from opentelemetry import trace
    except ImportError:
        return
    tracer = trace.get_tracer(tracer_name)
    with tracer.start_as_current_span("router.decide") as span:
        for key, value in routing_attributes(task, decision).items():
            span.set_attribute(key, value)
