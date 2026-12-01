import pytest

from pipeline.cost import compute_cost
from pipeline.schema import ModelSpec


def api_model() -> ModelSpec:
    return ModelSpec(
        model_id="api",
        family="test",
        hosting="api",
        price_input_per_mtok=1.0,
        price_output_per_mtok=2.0,
        price_reasoning_per_mtok=4.0,
        reasoning_in_output=True,
    )


def test_api_cost_includes_reasoning_tokens():
    cost = compute_cost(api_model(), 1_000_000, 1_000_000, 250_000, 100.0, 1000.0)
    assert cost.input_usd == pytest.approx(1.0)
    assert cost.output_usd == pytest.approx(1.5)
    assert cost.reasoning_usd == pytest.approx(1.0)
    assert cost.total_usd == pytest.approx(3.5)
    assert cost.source == "api_tokens"


def test_reasoning_tokens_already_in_output_are_not_double_billed():
    model = api_model()
    model.price_reasoning_per_mtok = None
    cost = compute_cost(model, 0, 1_000_000, 1_000_000, 0.0, 1000.0)
    assert cost.total_usd == pytest.approx(2.0)


def test_self_hosted_cost_uses_gpu_seconds():
    model = ModelSpec(
        model_id="local",
        family="test",
        hosting="self_hosted",
        gpu_cost_per_second=0.5,
        gpu_utilization=0.5,
    )
    cost = compute_cost(model, 100, 200, 0, 100.0, 2000.0)
    assert cost.total_usd == pytest.approx(2.0)
    assert cost.source == "self_hosted_gpu_seconds"


def test_mock_cost_is_zero():
    model = ModelSpec(model_id="mock", family="test", hosting="mock")
    cost = compute_cost(model, 100, 200)
    assert cost.total_usd == 0.0
    assert cost.source == "mock"


def test_self_hosted_profile_shares_gpu_across_concurrent_requests():
    model = ModelSpec(
        model_id="local",
        family="test",
        hosting="self_hosted",
        gpu_cost_per_second=0.4,
        gpu_utilization=1.0,
        serving_concurrency=4,
        selfhost_ttft_ms=200.0,
        selfhost_tpot_ms=20.0,
    )
    # (200 + 20 x 90) ms = 2.0 s per request; 4 share the GPU -> 0.5 GPU-s
    cost = compute_cost(model, 100, 90, 0, 999.0, 99999.0)
    assert cost.total_usd == pytest.approx(0.2)
    assert cost.source == "self_hosted_gpu_seconds@c4"
