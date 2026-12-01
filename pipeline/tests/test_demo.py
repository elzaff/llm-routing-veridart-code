from pathlib import Path

import pandas as pd
import pytest

from pipeline.run import run_demo


def test_demo_runs_end_to_end(tmp_path: Path):
    paths = run_demo(tmp_path / "demo", repeats=1, verbose=False)
    for key in (
        "runs",
        "aggregate",
        "results",
        "summary",
        "bootstrap",
        "per_task",
        "paired",
        "ablations",
        "verifier",
        "apgr",
    ):
        assert Path(paths[key]).exists()
    ablations = pd.read_csv(paths["ablations"])
    assert {
        "base",
        "knn_only",
        "hard_filter",
        "raw_prompt",
        "price_100x",
        "lambda_0.2",
        "price_100x_lambda_0.2",
    }.issubset(set(ablations["policy"]))
    base = ablations.set_index("policy").loc["base"]
    assert base["decision_divergence_mean"] == 0.0
    verifier = pd.read_csv(paths["verifier"]).set_index("policy")
    # No verification must replay exactly the router's choice.
    summary = pd.read_csv(paths["summary"])
    tuned = summary[(summary["split"] == "cv") & (summary["policy"] == "router_tuned")]
    assert verifier.loc["verifier_none", "quality_mean"] == pytest.approx(
        tuned["quality_mean"].iloc[0]
    )
    assert verifier.loc["verifier_none", "escalation_rate_mean"] == 0.0
    always = verifier.loc["verifier_always"]
    assert always["escalation_rate_mean"] > 0
    assert always["mean_cost_mean"] >= verifier.loc["verifier_none", "mean_cost_mean"]
    per_task = pd.read_csv(paths["per_task"])
    assert {
        "router_tuned",
        "router_lambda",
        "router_knn_tuned",
        "router_knn_lambda",
    }.issubset(set(per_task["policy"]))
    tasks = pd.read_csv(paths["aggregate"])["task_id"].nunique()
    cv_router = per_task[(per_task["split"] == "cv") & (per_task["policy"] == "router")]
    assert cv_router["task_id"].nunique() == tasks == len(cv_router)
    paired = pd.read_csv(paths["paired"])
    assert "router" not in set(paired["policy"])
    assert paired["mcnemar_p_holm"].between(0.0, 1.0).all()
    results = pd.read_csv(paths["results"])
    assert {"router", "cheapest", "strongest", "oracle"}.issubset(
        set(results["policy"])
    )
    apgr = pd.read_csv(paths["apgr"])
    assert not apgr.empty
    assert apgr["apgr"].between(0.0, 1.0).all()
