"""Fast unit tests for Week 10 leaderboard, API sensitivity, and online VeriDART service."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from pipeline.backends import GenerationResult, ModelBackend
from pipeline.schema import ModelSpec, Task
from pipeline.service import build_router_from_aggregate, create_app
from pipeline.tests.test_week9_routers import _make_synthetic_run_dir
from pipeline.week10_eval_thinking import PROPORTIONAL_API_SCENARIOS, build_proportional_api_view, run_week10_eval


class _DummyCascadeBackend(ModelBackend):
    def __init__(self) -> None:
        self.prompts_seen: list[tuple[str, str, int]] = []

    def generate(
        self,
        task: Task,
        model: ModelSpec,
        prompt: str,
        *,
        temperature: float = 0.2,
        top_p: float = 0.95,
        max_tokens: int = 1024,
        seed: int | None = None,
        run_id: int = 0,
    ) -> GenerationResult:
        self.prompts_seen.append((model.model_id, prompt, run_id))
        if model.model_id == "m_cheap":
            # Invalid syntax on cheap draft -> triggers cascade/DART escalation
            text = "```python\ndef broken(:\n```"
        else:
            text = "```python\ndef ok():\n    return 42\n```"
        return GenerationResult(
            text=text,
            model_id=model.model_id,
            prompt_tokens=20,
            output_tokens=15,
            reasoning_tokens=0,
            ttft_ms=5.0,
            total_latency_ms=25.0,
        )


def test_service_multiturn_cascade_and_metrics(tmp_path: Path) -> None:
    run_dir = _make_synthetic_run_dir(tmp_path)
    from pipeline.datasets import load_tasks
    from pipeline.evaluate import aggregate_runs
    from pipeline.run import load_runs

    tasks = load_tasks(run_dir / "tasks.jsonl")
    runs = load_runs(run_dir / "runs.jsonl")
    agg = aggregate_runs(runs, tasks)
    agg_path = tmp_path / "agg.csv"
    agg.to_csv(agg_path, index=False)

    models = [
        ModelSpec(model_id="m_cheap", family="qwen3", hosting="self_hosted", gpu_cost_per_second=0.0003),
        ModelSpec(model_id="m_mid", family="qwen3", hosting="self_hosted", gpu_cost_per_second=0.0003),
        ModelSpec(model_id="m_strong", family="qwen3", hosting="self_hosted", gpu_cost_per_second=0.0005),
    ]
    router = build_router_from_aggregate(agg_path, tau=0.4, models=models)
    backend = _DummyCascadeBackend()
    app = create_app(router, models, backend=backend, proxy=True)
    client = TestClient(app)

    resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {"role": "system", "content": "You are a Python expert."},
                {"role": "user", "content": "Write function solve_0(n)"},
            ],
            "router": {"cascade": True, "fallback_model": "m_strong"},
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["router"]["escalated"] is True
    assert body["router"]["final_model"] == "m_strong"
    assert body["router"]["drafts_used"] == 2
    assert "return 42" in body["choices"][0]["message"]["content"]
    # Verify multi-turn system + user history reached backend
    assert "[SYSTEM]: You are a Python expert." in backend.prompts_seen[0][1]

    m_resp = client.get("/metrics")
    assert m_resp.status_code == 200
    m_data = m_resp.json()
    assert m_data["requests"] == 1
    assert m_data["cascades"] == 1
    assert m_data["escalations"] == 1
    assert m_data["escalation_rate"] == 1.0


def test_week10_leaderboard_and_proportional_api(tmp_path: Path) -> None:
    run_dir = _make_synthetic_run_dir(tmp_path)
    prop_dir = tmp_path / "prop_api"
    build_proportional_api_view(
        run_dir,
        prop_dir,
        {"m_cheap": (0.05, 0.15), "m_mid": (0.15, 0.45), "m_strong": (0.50, 1.50)},
        "prop_test",
    )
    assert (prop_dir / "runs.jsonl").is_file()

    out_dir = tmp_path / "week10_out"
    board = run_week10_eval(
        run_dir,
        out_dir,
        use_minilm=False,
        run_dryrun=False,
        run_cruxi_ablation=False,
        include_proportional_api=True,
    )
    assert "gpu" in set(board["scenario"])
    assert "api_scale_1x_3x_10x" in set(board["scenario"])
    assert (out_dir / "week10_leaderboard.csv").is_file()
    assert (out_dir / "charts/pareto_frontier.png").is_file()
    assert (out_dir / "charts/oracle_gap_waterfall.png").is_file()
    assert (out_dir / "charts/api_sensitivity.png").is_file()
