"""Cost accounting for API and self-hosted models.

API cost is token-based. Self-hosted cost is GPU-seconds, not an invented
per-token price. Keeping this module separate from the router makes the
assumption auditable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .schema import ModelSpec


@dataclass
class CostBreakdown:
    input_usd: float
    output_usd: float
    reasoning_usd: float
    total_usd: float
    source: str

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


def _api_cost(
    model: ModelSpec,
    prompt_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
) -> CostBreakdown:
    input_usd = prompt_tokens * model.price_input_per_mtok / 1_000_000
    reasoning_price = model.price_reasoning_per_mtok
    if reasoning_price is None:
        reasoning_price = model.price_output_per_mtok
    if model.reasoning_in_output:
        billable_output = max(0, output_tokens - reasoning_tokens)
    else:
        billable_output = output_tokens
    output_usd = billable_output * model.price_output_per_mtok / 1_000_000
    reasoning_usd = reasoning_tokens * reasoning_price / 1_000_000
    total = input_usd + output_usd + reasoning_usd
    source = "api_tokens" if total > 0 else "unpriced_api"
    return CostBreakdown(input_usd, output_usd, reasoning_usd, total, source)


def _self_hosted_cost(
    model: ModelSpec,
    total_latency_ms: float,
    output_tokens: float = 0.0,
) -> CostBreakdown:
    # With a serving profile, request time = TTFT + TPOT x output tokens at the
    # deployment concurrency, and N concurrent requests share one GPU-second.
    # Without one, fall back to the measured (single-request) latency.
    if model.selfhost_tpot_ms > 0:
        request_ms = model.selfhost_ttft_ms + model.selfhost_tpot_ms * output_tokens
        source = f"self_hosted_gpu_seconds@c{max(model.serving_concurrency, 1)}"
    else:
        request_ms = total_latency_ms
        source = "self_hosted_gpu_seconds"
    utilization = max(model.gpu_utilization, 1e-9)
    concurrency = max(model.serving_concurrency, 1)
    gpu_seconds = (request_ms / 1000.0) / concurrency / utilization
    total = gpu_seconds * model.gpu_cost_per_second
    if total <= 0:
        source = "unpriced_self_hosted"
    return CostBreakdown(0.0, 0.0, 0.0, total, source)


def compute_cost(
    model: ModelSpec,
    prompt_tokens: int,
    output_tokens: int,
    reasoning_tokens: int = 0,
    ttft_ms: float = 0.0,
    total_latency_ms: float = 0.0,
) -> CostBreakdown:
    if model.hosting == "self_hosted":
        return _self_hosted_cost(model, total_latency_ms, output_tokens)
    if model.hosting == "mock":
        return CostBreakdown(0.0, 0.0, 0.0, 0.0, "mock")
    return _api_cost(model, prompt_tokens, output_tokens, reasoning_tokens)


def cost_per_1k_requests(per_request_usd: float) -> float:
    return per_request_usd * 1000.0


def relative_cost(total_usd: float, baseline_usd: float) -> float:
    if baseline_usd <= 0:
        return 0.0 if total_usd <= 0 else float("inf")
    return total_usd / baseline_usd
