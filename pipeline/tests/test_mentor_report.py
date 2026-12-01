import json

import numpy as np
import pandas as pd
import pytest

from pipeline.extra_experiments import (
    CPU_USD_PER_SECOND,
    _pick,
    api_cost_view,
    api_price,
    chain_rows,
    joint_summary,
    sample_test_summary,
    sweep_summary,
    truncation_cause,
)
from pipeline.modal_batch import split_thinking


def test_split_thinking_keeps_only_the_answer():
    assert split_thinking([1, 2, 99, 3, 4], 99) == ([3, 4], 3)
    assert split_thinking([1, 2, 3], 99) == ([], 3)


def test_truncation_cause():
    assert truncation_cause("x = 1\n" * 40) == "repeat"
    assert truncation_cause("Let me think about the graph first, then count paths.") == "no_code"
    assert truncation_cause("Here:\n```python\ndef f(a):\n    return a + 1\n") == "long"


def test_think_variant_takes_base_price():
    assert api_price("qwen3-8b-think") == api_price("qwen3-8b")


def test_api_cost_view_prices_tokens(tmp_path):
    source = tmp_path / "run"
    source.mkdir()
    row = {"model_id": "qwen3.8-27b", "prompt_tokens": 1000, "output_tokens": 2000, "cost_usd": 9}
    (source / "runs.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (source / "models.yaml").write_text(
        "models:\n- model_id: qwen3.8-27b\n  hosting: self_hosted\n", encoding="utf-8"
    )
    (source / "tasks.jsonl").write_text("", encoding="utf-8")
    (source / "experiment.yaml").write_text("", encoding="utf-8")
    api_cost_view(source, tmp_path / "api")
    out = json.loads((tmp_path / "api" / "runs.jsonl").read_text(encoding="utf-8"))
    pin, pout = api_price("qwen3.8-27b")
    assert out["cost_usd"] == pytest.approx((1000 * pin + 2000 * pout) / 1_000_000)
    assert out["hosting"] == "api"


def test_sweep_summary_of_a_linear_curve_matches_random_routing():
    curve = pd.DataFrame(
        {"strong_call_rate": [0.25, 0.5], "cost_position": [0.25, 0.5], "pgr": [0.25, 0.5]}
    )
    row = sweep_summary(curve).iloc[0]
    assert row["apgr"] == pytest.approx(0.5)
    assert row["cpt_80"] == pytest.approx(0.8)


def test_chain_rows_replay_only_tasks_with_real_sample_tests():
    runs = pd.DataFrame(
        [
            # cheap answer accepted on run 0 (wrong), rejected on run 1 -> strong (right)
            ("t1", "function_writing", "cheap", 0, True, True, False, 1.0),
            ("t1", "function_writing", "cheap", 1, True, False, False, 1.0),
            ("t1", "function_writing", "strong", 0, True, True, True, 10.0),
            ("t1", "function_writing", "strong", 1, True, True, True, 10.0),
            ("t2", "code_reasoning", "cheap", 0, True, True, True, 1.0),
            ("t2", "code_reasoning", "strong", 0, True, True, True, 10.0),
        ],
        columns=["task_id", "task_type", "model_id", "run_id", "compile_ok",
                 "sample_tests_ok", "full_tests_ok", "cost_usd"],
    )
    aggregate = runs.assign(dataset="d", prompt="p")
    rows = chain_rows(runs, aggregate, "strong")
    assert list(rows["task_id"]) == ["t1"]
    row = rows.iloc[0]
    assert row["model_id"] == "cheap>strong"
    assert row["pass_rate"] == pytest.approx(0.5)
    assert row["mean_cost"] == pytest.approx((1.0 + 11.0) / 2)
    assert row["escalation_rate"] == pytest.approx(0.5)


def test_pick_maximises_quality_minus_lambda_cost_and_can_drop_options():
    scores = {"t": [(0.9, 10.0, "strong"), (0.6, 1.0, "cheap"), (0.85, 4.0, "cheap>strong")]}
    assert _pick(scores, 0.0) == {"t": "strong"}
    assert _pick(scores, 0.02) == {"t": "cheap>strong"}
    assert _pick(scores, 0.02, drop={"cheap>strong"}) == {"t": "strong"}
    assert _pick(scores, 1.0) == {"t": "cheap"}


def test_joint_summary_pairs_tasks_against_strongest():
    rows = []
    for task, (q_strong, q_joint, option) in enumerate([(1.0, 1.0, "a>s"), (0.0, 1.0, "b"), (1.0, 0.0, "a>s"), (1.0, 1.0, "s")]):
        rows.append({"task_id": str(task), "fold": 0, "policy": "strongest", "model_id": "s",
                     "pass_rate": q_strong, "mean_cost": 2.0, "gain": np.nan})
        rows.append({"task_id": str(task), "fold": 0, "policy": "joint_lambda", "model_id": option,
                     "pass_rate": q_joint, "mean_cost": 1.0, "gain": 0.1})
    summary = joint_summary(pd.DataFrame(rows)).set_index("policy")
    joint = summary.loc["joint_lambda"]
    assert joint["quality_diff_vs_strongest"] == pytest.approx(0.0)
    assert joint["cost_vs_strongest"] == pytest.approx(0.5)
    assert joint["share a>s"] == pytest.approx(0.5)
    assert joint["gains_per_fold"] == "0.1"
    assert summary.loc["strongest", "share a>s"] == 0.0


def test_sample_test_summary_prices_cpu_seconds():
    timings = pd.DataFrame(
        {"task_type": ["algorithm", "bug_fixing"], "seconds": [0.2, 0.4],
         "sample_ok": [True, False], "logged_sample_ok": [True, True]}
    )
    api_runs = pd.DataFrame({"task_type": ["algorithm", "data_science"], "model_id": ["m", "m"],
                             "cost_usd": [0.001, 0.5]})
    row = sample_test_summary(timings, api_runs).set_index("group").loc["all"]
    assert row["cpu_s_per_1k"] == pytest.approx(300.0)
    assert row["cpu_usd_per_1k"] == pytest.approx(300.0 * CPU_USD_PER_SECOND)
    assert row["agrees_with_log"] == pytest.approx(0.5)
    assert row["api_usd_per_1k m"] == pytest.approx(1.0)
