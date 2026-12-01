import numpy as np
import pandas as pd

from pipeline.evaluate import (
    aggregate_runs,
    apgr_curve,
    assign_folds,
    bootstrap_ci,
    bootstrap_summary,
    holm,
    leave_one_dataset_out,
    mcnemar_exact,
    oracle_selections,
    paired_tests,
    scale_price_ratio,
)


def test_aggregate_runs_computes_pass_rate_and_mean_cost():
    runs = pd.DataFrame(
        [
            {
                "task_id": "t1",
                "dataset": "d",
                "task_type": "function_writing",
                "prompt": "p1",
                "model_id": "m1",
                "run_id": 0,
                "full_tests_ok": True,
                "compile_ok": True,
                "sample_tests_ok": True,
                "cost_usd": 0.10,
                "total_latency_ms": 100.0,
                "ttft_ms": 10.0,
                "output_tokens": 10,
            },
            {
                "task_id": "t1",
                "dataset": "d",
                "task_type": "function_writing",
                "prompt": "p1",
                "model_id": "m1",
                "run_id": 1,
                "full_tests_ok": False,
                "compile_ok": True,
                "sample_tests_ok": False,
                "cost_usd": 0.30,
                "total_latency_ms": 300.0,
                "ttft_ms": 30.0,
                "output_tokens": 30,
            },
        ]
    )
    aggregate = aggregate_runs(runs)
    row = aggregate.iloc[0]
    assert row["pass_rate"] == 0.5
    assert row["mean_cost"] == 0.2
    assert row["runs"] == 2


def test_assign_folds_is_stratified_when_enough_data():
    tasks = pd.DataFrame(
        [
            {
                "task_id": f"t{index}",
                "task_type": "function_writing" if index < 4 else "algorithm",
            }
            for index in range(8)
        ]
    )
    folded = assign_folds(tasks, n_splits=4, seed=1)
    assert set(folded["fold"]) == {0, 1, 2, 3}
    counts = folded.groupby(["fold", "task_type"]).size().unstack(fill_value=0)
    assert (counts == 1).all().all()


def test_apgr_curve_area_and_crossing():
    curve = pd.DataFrame(
        {
            "strong_call_rate": [0.0, 0.5, 1.0],
            "pgr": [0.0, 0.5, 1.0],
        }
    )
    area, crossing = apgr_curve(curve, target_pgr=0.9)
    assert abs(area - 0.5) < 1e-9
    assert abs(crossing - 0.9) < 1e-9


def test_bootstrap_ci_brackets_mean():
    values = list(range(10))
    low, high = bootstrap_ci(values, samples=200, seed=3)
    assert low <= sum(values) / len(values) <= high


def test_holm_matches_hand_computation():
    adjusted = holm([0.01, 0.04, 0.03])
    # sorted 0.01, 0.03, 0.04 -> 0.03, 0.06, 0.06 (monotone), mapped back
    assert list(np.round(adjusted, 6)) == [0.03, 0.06, 0.06]


def test_mcnemar_counts_only_discordant_pairs():
    a = np.array([True] * 8 + [False] * 2 + [True] * 5)
    b = np.array([False] * 8 + [True] * 2 + [True] * 5)
    a_only, b_only, p = mcnemar_exact(a, b)
    assert (a_only, b_only) == (8, 2)
    assert abs(p - 0.109375) < 1e-9  # exact two-sided binomial, n=10, k=8
    assert mcnemar_exact(a, a)[2] == 1.0


def _per_task(policy: str, pass_rates: list[float], cost: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "split": "cv",
            "policy": policy,
            "task_id": [f"t{index}" for index in range(len(pass_rates))],
            "pass_rate": pass_rates,
            "mean_cost": cost,
        }
    )


def test_bootstrap_summary_resamples_tasks():
    frame = _per_task("router", [0.0, 1.0] * 10, 0.01)
    row = bootstrap_summary(frame, samples=200, seed=1).iloc[0]
    assert row["tasks"] == 20
    assert row["quality_ci_low"] < 0.5 < row["quality_ci_high"]


def test_paired_tests_reference_minus_other():
    router = _per_task("router", [1.0] * 12, 0.01)
    cheap = _per_task("cheapest", [0.0] * 12, 0.001)
    same = _per_task("strongest", [1.0] * 12, 0.01)
    result = paired_tests(
        pd.concat([router, cheap, same]), samples=200, seed=1
    ).set_index("policy")
    assert result.loc["cheapest", "quality_diff"] == 1.0
    assert result.loc["cheapest", "cost_diff"] > 0
    assert result.loc["cheapest", "solved_ref_only"] == 12
    assert result.loc["cheapest", "mcnemar_p"] < 0.001
    assert result.loc["strongest", "wilcoxon_quality_p"] == 1.0
    assert result.loc["strongest", "mcnemar_p_holm"] == 1.0


def test_scale_price_ratio_hits_target_and_keeps_order():
    aggregate = pd.DataFrame(
        {
            "task_id": ["t1", "t1", "t1", "t2", "t2", "t2"],
            "model_id": ["a", "b", "c"] * 2,
            "mean_cost": [0.001, 0.004, 0.010, 0.001, 0.004, 0.010],
        }
    )
    scaled = scale_price_ratio(aggregate, 100.0)
    means = scaled.groupby("model_id")["mean_cost"].mean()
    assert abs(means["c"] / means["a"] - 100.0) < 1e-9
    assert means["a"] < means["b"] < means["c"]
    assert abs(means["a"] - 0.001) < 1e-12  # cheapest model is the anchor


def test_oracle_picks_best_quality_then_cheapest():
    aggregate = pd.DataFrame(
        [
            ("t1", "d", "function_writing", "p1", "m1", 0.9, 0.01),
            ("t1", "d", "function_writing", "p1", "m2", 0.9, 0.005),
            ("t2", "d", "algorithm", "p2", "m1", 0.2, 0.01),
            ("t2", "d", "algorithm", "p2", "m2", 0.8, 0.005),
        ],
        columns=[
            "task_id",
            "dataset",
            "task_type",
            "prompt",
            "model_id",
            "pass_rate",
            "mean_cost",
        ],
    )
    tasks = pd.DataFrame(
        [
            {"task_id": "t1", "task_type": "function_writing"},
            {"task_id": "t2", "task_type": "algorithm"},
        ]
    )
    selections = oracle_selections(aggregate, tasks, ["m1", "m2"])
    assert selections == {"t1": "m2", "t2": "m2"}


def _grouped_tasks() -> pd.DataFrame:
    rows = []
    for index in range(10):
        group = {"group": f"humaneval/{index}"}
        rows.append(
            {"task_id": f"he/{index}", "dataset": "he", "task_type": "function_writing", "metadata": group}
        )
        rows.append(
            {"task_id": f"fix/{index}", "dataset": "fix", "task_type": "bug_fixing", "metadata": group}
        )
    rows += [
        {"task_id": f"mbpp/{index}", "dataset": "mbpp", "task_type": "function_writing", "metadata": {}}
        for index in range(10)
    ]
    return pd.DataFrame(rows)


def test_assign_folds_keeps_source_twins_in_one_fold():
    folded = assign_folds(_grouped_tasks(), n_splits=5, seed=3)
    by_id = folded.set_index("task_id")["fold"]
    assert all(by_id[f"he/{i}"] == by_id[f"fix/{i}"] for i in range(10))
    assert folded["fold"].nunique() == 5


def test_lodo_removes_twins_of_held_out_tasks_from_training():
    splits = {name: (train, test) for train, test, name in leave_one_dataset_out(_grouped_tasks())}
    train, test = splits["fix"]
    assert set(test["dataset"]) == {"fix"}
    assert set(train["dataset"]) == {"mbpp"}  # every he/* twin is excluded


def test_select_tau_uses_training_quality_and_prefers_cheap_values():
    from pipeline.config import ExperimentConfig
    from pipeline.evaluate import select_gain, select_tau
    from pipeline.schema import ModelSpec

    rows, tasks = [], []
    for index in range(12):
        task_id = f"t{index}"
        task_type = "function_writing" if index % 2 else "algorithm"
        tasks.append({"task_id": task_id, "dataset": "d", "task_type": task_type, "prompt": f"solve problem {index}"})
        for model_id, quality, cost in (("cheap", 0.4, 0.001), ("strong", 0.9, 0.01)):
            rows.append(
                {
                    "task_id": task_id,
                    "dataset": "d",
                    "task_type": task_type,
                    "prompt": f"solve problem {index}",
                    "model_id": model_id,
                    "pass_rate": quality,
                    "mean_cost": cost,
                    "mean_latency_ms": 1.0,
                }
            )
    specs = [ModelSpec("cheap", "t", "mock"), ModelSpec("strong", "t", "mock")]
    tau = select_tau(pd.DataFrame(tasks), pd.DataFrame(rows), specs, ExperimentConfig())
    # tau <= 0.4 settles for the weak model; 0.5 is the first value that buys quality.
    assert tau == 0.5
    frame = pd.DataFrame(rows)
    frame.loc[frame["model_id"] == "cheap", "pass_rate"] = 0.85
    # Strong wins only while 0.05 > 0.9 * g, so large gains lose quality on validation.
    gain = select_gain(pd.DataFrame(tasks), frame, specs, ExperimentConfig(), 0.01)
    assert gain == 0.02


def test_select_knn_trusts_neighbours_when_they_are_informative():
    from pipeline.config import ExperimentConfig
    from pipeline.evaluate import select_knn
    from pipeline.schema import ModelSpec

    rows, tasks = [], []
    for index in range(40):
        cluster = "alpha" if index % 2 else "beta"
        task_id = f"t{index}"
        task_type = "algorithm" if index % 4 < 2 else "function_writing"
        prompt = f"{cluster} {cluster} {cluster} item"
        tasks.append({"task_id": task_id, "dataset": "d", "task_type": task_type, "prompt": prompt})
        rows.append(
            {
                "task_id": task_id,
                "dataset": "d",
                "task_type": task_type,
                "prompt": prompt,
                "model_id": "m",
                "pass_rate": 1.0 if cluster == "alpha" else 0.0,
                "mean_cost": 0.01,
                "mean_latency_ms": 1.0,
            }
        )
    config = ExperimentConfig()
    tuned = select_knn(pd.DataFrame(tasks), pd.DataFrame(rows), [ModelSpec("m", "t", "mock")], config)
    # Quality depends on the cluster, not the task type, so the prior must weigh little.
    assert tuned.kappa == 1.0
    assert (config.k, config.kappa) == (5, 4.0)  # the input config is not mutated


def test_replay_chain_escalates_only_when_sample_tests_fail():
    from pipeline.extra_experiments import replay_chain

    runs = pd.DataFrame(
        [
            ("t1", 0, "cheap", True, True, True, 1.0),
            ("t1", 0, "strong", True, True, True, 10.0),
            ("t2", 0, "cheap", True, False, False, 1.0),
            ("t2", 0, "strong", True, True, True, 10.0),
            ("t3", 0, "cheap", True, True, False, 1.0),
            ("t3", 0, "strong", True, True, True, 10.0),
        ],
        columns=["task_id", "run_id", "model_id", "compile_ok", "sample_tests_ok", "full_tests_ok", "cost_usd"],
    )
    result = replay_chain(runs, ["cheap", "strong"]).set_index("task_id")
    assert result.loc["t1", "cost"] == 1.0 and result.loc["t1", "passed"]
    assert result.loc["t2", "cost"] == 11.0 and result.loc["t2", "passed"]
    assert result.loc["t2", "escalated"] and not result.loc["t1", "escalated"]
    # False accept: cheap passed the sample test but fails the full test.
    assert result.loc["t3", "cost"] == 1.0 and not result.loc["t3", "passed"]
