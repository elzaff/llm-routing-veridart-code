"""Aggregation, cross-validation, baselines, and routing metrics."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from multiprocessing import get_context
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .config import ExperimentConfig
from .prompts import render_prompt
from .router import KNNRouter, RoutingTable, build_embedder, compute_rci
from .schema import ModelSpec, Task


def aggregate_runs(
    runs: pd.DataFrame, tasks: Iterable[Task] | None = None
) -> pd.DataFrame:
    required = {
        "task_id",
        "dataset",
        "task_type",
        "model_id",
        "run_id",
        "full_tests_ok",
        "cost_usd",
    }
    missing = required - set(runs.columns)
    if missing:
        raise ValueError(f"missing columns in runs: {sorted(missing)}")
    frame = runs.copy()
    if "prompt" not in frame.columns:
        if tasks is None:
            raise ValueError("runs need a prompt column or a tasks iterable")
        # Router embeds the standardised prompt the models saw, not the raw dataset text.
        task_rows = pd.DataFrame(
            [{"task_id": task.task_id, "prompt": render_prompt(task)} for task in tasks]
        )
        frame = frame.merge(task_rows, on="task_id", how="left")
    group_cols = ["task_id", "dataset", "task_type", "prompt", "model_id"]
    columns = {
        "runs": ("run_id", "count"),
        "pass_rate": ("full_tests_ok", "mean"),
        "compile_rate": ("compile_ok", "mean"),
        "sample_pass_rate": ("sample_tests_ok", "mean"),
        "mean_cost": ("cost_usd", "mean"),
        "mean_latency_ms": ("total_latency_ms", "mean"),
        "mean_ttft_ms": ("ttft_ms", "mean"),
        "mean_output_tokens": ("output_tokens", "mean"),
    }
    # Token counts feed the router's cost estimate; older run logs may lack them.
    for name, source in (
        ("mean_prompt_tokens", "prompt_tokens"),
        ("mean_reasoning_tokens", "reasoning_tokens"),
    ):
        if source in frame.columns:
            columns[name] = (source, "mean")
    return frame.groupby(group_cols, dropna=False).agg(**columns).reset_index()


def task_groups(tasks: pd.DataFrame) -> pd.Series:
    """Source-problem group per task (``metadata["group"]``, else the task id).

    Tasks derived from the same problem (HumanEval+ and HumanEvalFix twins)
    share a group and must never sit on both sides of a split.
    """
    ids = tasks["task_id"].astype(str)
    if "metadata" not in tasks.columns:
        return ids
    groups = tasks["metadata"].map(
        lambda meta: meta.get("group") if isinstance(meta, dict) else None
    )
    return groups.where(groups.notna(), ids).astype(str)


def assign_folds(
    tasks: pd.DataFrame, n_splits: int = 5, seed: int = 42
) -> pd.DataFrame:
    if "task_type" not in tasks.columns:
        raise ValueError("tasks need a task_type column")
    frame = tasks.copy().reset_index(drop=True)
    counts = frame["task_type"].value_counts()
    if counts.empty or int(counts.min()) < 2:
        frame["fold"] = 0
        return frame
    effective = min(n_splits, int(counts.min()))
    groups = task_groups(frame)
    frame["fold"] = -1
    if groups.duplicated().any():
        splitter = StratifiedGroupKFold(n_splits=effective, shuffle=True, random_state=seed)
        splits = splitter.split(frame, frame["task_type"], groups)
    else:
        splits = StratifiedKFold(
            n_splits=effective, shuffle=True, random_state=seed
        ).split(frame, frame["task_type"])
    for fold, (_, test_index) in enumerate(splits):
        frame.loc[test_index, "fold"] = fold
    return frame


def leave_one_dataset_out(tasks: pd.DataFrame):
    datasets = sorted(str(value) for value in tasks["dataset"].unique())
    if len(datasets) < 2:
        return
    groups = task_groups(tasks)
    for dataset in datasets:
        test_mask = tasks["dataset"].astype(str) == dataset
        # Twins of held-out tasks (same source problem) leave training too.
        train_mask = ~test_mask & ~groups.isin(set(groups[test_mask]))
        yield tasks.loc[train_mask].copy(), tasks.loc[test_mask].copy(), dataset


@dataclass
class PolicySet:
    strongest: str
    cheapest: str
    best_single: str
    task_type_best: dict[str, str]
    mean_quality: dict[str, float]
    mean_cost: dict[str, float]


def build_policies(
    train_aggregate: pd.DataFrame, strongest_model_id: str | None = None
) -> PolicySet:
    quality = train_aggregate.groupby("model_id")["pass_rate"].mean()
    cost = train_aggregate.groupby("model_id")["mean_cost"].mean()
    if quality.empty:
        raise ValueError("cannot build policies from an empty training set")
    strongest = strongest_model_id or str(quality.idxmax())
    if strongest not in quality.index:
        raise ValueError(f"strongest model {strongest!r} is not in the training set")
    cheapest = str(cost.idxmin())
    best_single = str(quality.idxmax())
    task_type_best: dict[str, str] = {}
    for task_type, group in train_aggregate.groupby("task_type"):
        task_type_best[str(task_type)] = str(
            group.groupby("model_id")["pass_rate"].mean().idxmax()
        )
    return PolicySet(
        strongest=strongest,
        cheapest=cheapest,
        best_single=best_single,
        task_type_best=task_type_best,
        mean_quality={str(k): float(v) for k, v in quality.items()},
        mean_cost={str(k): float(v) for k, v in cost.items()},
    )


def _task_model_matrix(
    aggregate: pd.DataFrame,
    tasks: pd.DataFrame,
    model_ids: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    task_ids = tasks["task_id"].astype(str).tolist()
    quality = aggregate.pivot_table(
        index="task_id", columns="model_id", values="pass_rate", aggfunc="mean"
    ).reindex(index=task_ids, columns=model_ids)
    cost = aggregate.pivot_table(
        index="task_id", columns="model_id", values="mean_cost", aggfunc="mean"
    ).reindex(index=task_ids, columns=model_ids)
    return quality.to_numpy(dtype=float), cost.to_numpy(dtype=float)


def _selected_rows(
    aggregate: pd.DataFrame,
    tasks: pd.DataFrame,
    selections: dict[str, str],
) -> pd.DataFrame:
    lookup = aggregate.set_index(["task_id", "model_id"])
    rows = []
    for task_id in tasks["task_id"].astype(str):
        model_id = selections.get(task_id)
        if model_id is None:
            rows.append(
                {
                    "task_id": task_id,
                    "pass_rate": np.nan,
                    "mean_cost": np.nan,
                    "mean_latency_ms": np.nan,
                }
            )
            continue
        key = (task_id, model_id)
        if key in lookup.index:
            row = lookup.loc[key]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            rows.append(
                {
                    "task_id": task_id,
                    "pass_rate": float(row.get("pass_rate", np.nan)),
                    "mean_cost": float(row.get("mean_cost", np.nan)),
                    "mean_latency_ms": float(row.get("mean_latency_ms", np.nan)),
                }
            )
        else:
            rows.append(
                {
                    "task_id": task_id,
                    "pass_rate": np.nan,
                    "mean_cost": np.nan,
                    "mean_latency_ms": np.nan,
                }
            )
    return pd.DataFrame(rows)


def _per_task_frame(
    aggregate: pd.DataFrame,
    tasks: pd.DataFrame,
    selections: dict[str, str],
    split: str,
    fold: int,
    policy: str,
) -> pd.DataFrame:
    # One row per test task: the unit that the bootstrap and paired tests resample.
    frame = _selected_rows(aggregate, tasks, selections)
    meta = tasks[["task_id", "task_type", "dataset"]].astype(str)
    frame = frame.merge(meta, on="task_id", how="left")
    frame["model_id"] = frame["task_id"].map(selections)
    frame["split"] = split
    frame["fold"] = fold
    frame["policy"] = policy
    return frame


def evaluate_selections(
    aggregate: pd.DataFrame,
    tasks: pd.DataFrame,
    selections: dict[str, str],
    model_ids: list[str],
    policies: PolicySet,
) -> dict[str, float | str]:
    quality, cost = _task_model_matrix(aggregate, tasks, model_ids)
    model_index = {model_id: index for index, model_id in enumerate(model_ids)}
    selected_indices = [
        model_index.get(selections.get(task_id, ""), 0)
        for task_id in tasks["task_id"].astype(str)
    ]
    rows = _selected_rows(aggregate, tasks, selections)
    mean_quality = (
        float(np.nanmean(rows["pass_rate"])) if rows["pass_rate"].notna().any() else 0.0
    )
    mean_cost = (
        float(np.nanmean(rows["mean_cost"])) if rows["mean_cost"].notna().any() else 0.0
    )
    total_cost = float(np.nansum(rows["mean_cost"]))
    strong_calls = sum(
        1 for value in selections.values() if value == policies.strongest
    )
    cheap_calls = sum(1 for value in selections.values() if value == policies.cheapest)
    q_cheap = policies.mean_quality.get(policies.cheapest, 0.0)
    q_strong = policies.mean_quality.get(policies.strongest, 1.0)
    pgr = (mean_quality - q_cheap) / (q_strong - q_cheap) if q_strong > q_cheap else 0.0
    rci = compute_rci(quality, cost, selected_indices)
    return {
        "quality": mean_quality,
        "mean_cost": mean_cost,
        "total_cost": total_cost,
        "pgr": float(pgr),
        "strong_call_rate": strong_calls / max(len(selections), 1),
        "cheap_call_rate": cheap_calls / max(len(selections), 1),
        "missing_rows": int(rows["pass_rate"].isna().sum()),
        **rci,
    }


def router_selections(
    router: KNNRouter,
    tasks: pd.DataFrame,
    model_ids: list[str],
    tau: float | None = None,
) -> dict[str, str]:
    original_tau = router.tau
    if tau is not None:
        router.tau = tau
    try:
        selections: dict[str, str] = {}
        for row in tasks.itertuples(index=False):
            task = Task.from_dict(row._asdict())
            decision = router.predict(task, allowed_models=model_ids)
            if decision.selected is not None:
                selections[task.task_id] = decision.selected.model_id
        return selections
    finally:
        router.tau = original_tau


TAU_GRID = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
GAIN_GRID = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)


def _nested_select(
    train_tasks: pd.DataFrame,
    aggregate: pd.DataFrame,
    model_specs: list[ModelSpec],
    config: ExperimentConfig,
    embedder_name: str,
    grid: tuple[float, ...],
    apply: Callable[[KNNRouter, float], None],
    fallback: float,
    inner_folds: int = 3,
) -> float:
    """Nested validation: pick a router setting on training tasks only.

    Inner folds of the training set score every value in ``grid``. Among the
    values within ``config.quality_tolerance`` of the best validation quality, the cheapest
    wins (lowest value on a tie). Falls back to ``fallback`` when the training
    set is too small to split.
    """
    model_ids = [model.model_id for model in model_specs]
    inner = assign_folds(train_tasks, n_splits=inner_folds, seed=config.seed)
    if inner["fold"].nunique() < 2:
        return fallback
    scored: dict[float, list[pd.DataFrame]] = {value: [] for value in grid}
    for fold in sorted(inner["fold"].unique()):
        fit_ids = inner.loc[inner["fold"] != fold, "task_id"]
        held_out = inner.loc[inner["fold"] == fold]
        router = KNNRouter(
            RoutingTable.from_dataframe(
                aggregate[aggregate["task_id"].isin(fit_ids)],
                embedder=build_embedder(embedder_name),
            ),
            k=config.k,
            kappa=config.kappa,
            tau=config.tau,
            margin=config.ragu_margin,
            models=model_specs,
            trust_task_type=config.given_task_type,
            quality_model=config.quality_model,
            cache_queries=True,
        )
        for value in grid:
            apply(router, value)
            choice = router_selections(router, held_out, model_ids)
            scored[value].append(_selected_rows(aggregate, held_out, choice))
    means = {value: pd.concat(frames).mean(numeric_only=True) for value, frames in scored.items()}
    best = max(row["pass_rate"] for row in means.values())
    floor = best - config.quality_tolerance
    eligible = [v for v, row in means.items() if row["pass_rate"] >= floor]
    return min(eligible, key=lambda value: (means[value]["mean_cost"], value))


def select_tau(
    train_tasks: pd.DataFrame,
    aggregate: pd.DataFrame,
    model_specs: list[ModelSpec],
    config: ExperimentConfig,
    embedder_name: str = "tfidf",
) -> float:
    return _nested_select(
        train_tasks,
        aggregate,
        model_specs,
        config,
        embedder_name,
        TAU_GRID,
        lambda router, tau: setattr(router, "tau", tau),
        config.tau,
    )


def select_gain(
    train_tasks: pd.DataFrame,
    aggregate: pd.DataFrame,
    model_specs: list[ModelSpec],
    config: ExperimentConfig,
    reference_cost: float,
    embedder_name: str = "tfidf",
) -> float:
    """Pick g for the trade-off rule, with lambda = g / ``reference_cost``."""
    if reference_cost <= 0:
        return 0.2
    return _nested_select(
        train_tasks,
        aggregate,
        model_specs,
        config,
        embedder_name,
        GAIN_GRID,
        lambda router, gain: setattr(router, "lam", gain / reference_cost),
        0.2,
    )


def _lambda_choice(
    router: KNNRouter,
    train_tasks: pd.DataFrame,
    train_aggregate: pd.DataFrame,
    test_tasks: pd.DataFrame,
    model_specs: list[ModelSpec],
    config: ExperimentConfig,
    policies: PolicySet,
    embedder_name: str,
) -> tuple[float, dict[str, str]]:
    reference = policies.mean_cost.get(policies.strongest, 0.0)
    gain = select_gain(train_tasks, train_aggregate, model_specs, config, reference, embedder_name)
    router.lam = gain / reference if reference > 0 else None
    try:
        model_ids = [model.model_id for model in model_specs]
        return gain, router_selections(router, test_tasks, model_ids)
    finally:
        router.lam = None


KNN_K_GRID = (3, 5, 10, 20)
KNN_KAPPA_GRID = (1.0, 2.0, 4.0, 8.0)


def select_knn(
    train_tasks: pd.DataFrame,
    aggregate: pd.DataFrame,
    model_specs: list[ModelSpec],
    config: ExperimentConfig,
    embedder_name: str = "tfidf",
    inner_folds: int = 3,
) -> ExperimentConfig:
    """Pick k and kappa on training tasks, by squared error of predicted quality.

    k and kappa control how good p_hat is, so they are scored on prediction
    error over every model, independent of any tau or lambda decision rule.
    Ties go to the smaller values. Returns a copy of ``config``.
    """
    if config.quality_model != "knn":
        return config  # k and kappa do not affect a learned quality model
    model_ids = [model.model_id for model in model_specs]
    inner = assign_folds(train_tasks, n_splits=inner_folds, seed=config.seed)
    if inner["fold"].nunique() < 2:
        return config
    actual = aggregate.set_index(["task_id", "model_id"])["pass_rate"].to_dict()
    errors: dict[tuple[int, float], list[float]] = {
        (k, kappa): [] for k in KNN_K_GRID for kappa in KNN_KAPPA_GRID
    }
    for fold in sorted(inner["fold"].unique()):
        fit_ids = inner.loc[inner["fold"] != fold, "task_id"]
        router = KNNRouter(
            RoutingTable.from_dataframe(
                aggregate[aggregate["task_id"].isin(fit_ids)],
                embedder=build_embedder(embedder_name),
            ),
            tau=config.tau,
            margin=config.ragu_margin,
            models=model_specs,
            trust_task_type=config.given_task_type,
            cache_queries=True,
        )
        held_out = [
            Task.from_dict(row._asdict())
            for row in inner.loc[inner["fold"] == fold].itertuples(index=False)
        ]
        for (k, kappa), squared in errors.items():
            router.k, router.kappa = k, kappa
            for task in held_out:
                for prediction in router.predict(task, allowed_models=model_ids).predictions:
                    truth = actual.get((task.task_id, prediction.model_id), np.nan)
                    if np.isfinite(truth):
                        squared.append((prediction.predicted_quality - truth) ** 2)
    best = min(errors, key=lambda key: (float(np.mean(errors[key])), key))
    return replace(config, k=best[0], kappa=best[1])


def _knn_tuned_policies(
    table: RoutingTable,
    train_tasks: pd.DataFrame,
    train_aggregate: pd.DataFrame,
    test_tasks: pd.DataFrame,
    model_specs: list[ModelSpec],
    config: ExperimentConfig,
    policies: PolicySet,
    embedder_name: str,
) -> dict[str, tuple[dict[str, str], dict[str, float]]]:
    """Router with k and kappa tuned, then tau and g re-tuned on top of them."""
    tuned = select_knn(train_tasks, train_aggregate, model_specs, config, embedder_name)
    router = KNNRouter(
        table,
        k=tuned.k,
        kappa=tuned.kappa,
        tau=config.tau,
        margin=config.ragu_margin,
        models=model_specs,
        trust_task_type=config.given_task_type,
        quality_model=config.quality_model,
        cache_queries=True,
    )
    model_ids = [model.model_id for model in model_specs]
    tau = select_tau(train_tasks, train_aggregate, model_specs, tuned, embedder_name)
    tau_choice = router_selections(router, test_tasks, model_ids, tau=tau)
    gain, lambda_choice = _lambda_choice(
        router, train_tasks, train_aggregate, test_tasks, model_specs, tuned, policies, embedder_name
    )
    shared = {"knn_k": tuned.k, "knn_kappa": tuned.kappa}
    return {
        "router_knn_tuned": (tau_choice, {**shared, "tau": tau}),
        "router_knn_lambda": (lambda_choice, {**shared, "tau": np.nan, "lambda_gain": gain}),
    }


def baseline_selections(
    tasks: pd.DataFrame,
    policies: PolicySet,
    model_ids: list[str],
    router_counts: dict[str, int] | None = None,
    seed: int = 42,
) -> dict[str, dict[str, str]]:
    rng = np.random.default_rng(seed)
    random_choice: dict[str, str] = {}
    for task_id in tasks["task_id"].astype(str):
        random_choice[task_id] = str(rng.choice(model_ids))
    if router_counts:
        weights = np.array(
            [max(router_counts.get(model_id, 0), 0) for model_id in model_ids],
            dtype=float,
        )
        if weights.sum() <= 0:
            weights = np.ones(len(model_ids), dtype=float)
        weights = weights / weights.sum()
        matched_rng = np.random.default_rng(seed + 1)
        matched = {
            str(task_id): str(matched_rng.choice(model_ids, p=weights))
            for task_id in tasks["task_id"].astype(str)
        }
    else:
        matched = random_choice
    return {
        "cheapest": {str(task_id): policies.cheapest for task_id in tasks["task_id"]},
        "strongest": {str(task_id): policies.strongest for task_id in tasks["task_id"]},
        "best_single": {
            str(task_id): policies.best_single for task_id in tasks["task_id"]
        },
        "task_type_best": {
            str(row.task_id): policies.task_type_best.get(
                str(row.task_type), policies.best_single
            )
            for row in tasks.itertuples(index=False)
        },
        "random": random_choice,
        "random_cost_matched": matched,
    }


def oracle_selections(
    aggregate: pd.DataFrame,
    tasks: pd.DataFrame,
    model_ids: list[str],
) -> dict[str, str]:
    quality, cost = _task_model_matrix(aggregate, tasks, model_ids)
    selections: dict[str, str] = {}
    for index, task_id in enumerate(tasks["task_id"].astype(str)):
        q_row = quality[index]
        c_row = cost[index]
        if not np.isfinite(q_row).any():
            selections[task_id] = model_ids[0]
            continue
        best_quality = np.nanmax(q_row)
        tied = np.where(np.isclose(q_row, best_quality, equal_nan=False))[0]
        if tied.size == 0:
            selections[task_id] = model_ids[int(np.nanargmax(q_row))]
            continue
        best_cost = np.nanmin(c_row[tied])
        cheapest_tied = [
            int(index) for index in tied if np.isclose(c_row[index], best_cost)
        ]
        selections[task_id] = model_ids[
            cheapest_tied[0] if cheapest_tied else int(tied[0])
        ]
    return selections


def bootstrap_ci(
    values: Iterable[float],
    samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    array = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if array.size < 2:
        mean = float(array.mean()) if array.size else 0.0
        return mean, mean
    rng = np.random.default_rng(seed)
    means = np.array(
        [
            rng.choice(array, size=array.size, replace=True).mean()
            for _ in range(samples)
        ]
    )
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def paired_bootstrap(
    a: Iterable[float],
    b: Iterable[float],
    samples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    left = np.asarray(list(a), dtype=float)
    right = np.asarray(list(b), dtype=float)
    if left.shape != right.shape:
        raise ValueError("paired samples must have the same length")
    diff = left - right
    low, high = bootstrap_ci(diff, samples=samples, seed=seed)
    return float(diff.mean()), low, high


def apgr_curve(
    curve: pd.DataFrame,
    target_pgr: float = 0.9,
) -> tuple[float, float]:
    if curve.empty:
        return 0.0, 1.0
    grouped = (
        curve.groupby("strong_call_rate", as_index=False)["pgr"]
        .mean()
        .sort_values("strong_call_rate")
    )
    x = np.concatenate(
        [[0.0], grouped["strong_call_rate"].to_numpy(dtype=float), [1.0]]
    )
    y = np.concatenate([[0.0], grouped["pgr"].to_numpy(dtype=float), [1.0]])
    x = np.clip(x, 0.0, 1.0)
    y = np.clip(y, 0.0, 1.0)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    area = (
        float(np.trapezoid(y, x)) if hasattr(np, "trapezoid") else float(np.trapz(y, x))
    )
    crossing = 1.0
    for index in range(1, len(x)):
        if y[index] >= target_pgr and y[index] > y[index - 1]:
            ratio = (target_pgr - y[index - 1]) / (y[index] - y[index - 1])
            crossing = float(x[index - 1] + ratio * (x[index] - x[index - 1]))
            break
        if y[index] >= target_pgr:
            crossing = float(x[index])
            break
    return max(0.0, min(area, 1.0)), max(0.0, min(crossing, 1.0))


def evaluate_cv(
    aggregate: pd.DataFrame,
    tasks: pd.DataFrame,
    model_specs: list[ModelSpec],
    config: ExperimentConfig,
    embedder_name: str = "tfidf",
    strongest_model_id: str | None = None,
    return_per_task: bool = False,
    workers: int = 1,
    tune_knn: bool = True,
    _partition: tuple[str, int | str] | None = None,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Fold-level metrics; with ``return_per_task`` also per-task selections.

    Per-task rows use the router at ``config.tau`` and every baseline, so the
    bootstrap and paired tests resample tasks instead of fold means.
    """
    model_ids = [model.model_id for model in model_specs]
    strongest_model_id = strongest_model_id or config.strongest_model_id
    tasks = assign_folds(tasks, n_splits=config.folds, seed=config.seed)
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if workers > 1 and _partition is None:
        partitions = [("cv", int(fold)) for fold in sorted(tasks["fold"].unique())]
        lodo = list(leave_one_dataset_out(tasks) or [])
        partitions.extend(("lodo", dataset) for _, _, dataset in lodo)
        jobs = [
            (
                aggregate,
                tasks,
                model_specs,
                config,
                embedder_name,
                strongest_model_id,
                tune_knn,
                partition,
            )
            for partition in partitions
        ]
        completed = {}
        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)), mp_context=get_context("spawn")
        ) as pool:
            futures = {
                pool.submit(_evaluate_cv_partition, job): partition
                for job, partition in zip(jobs, partitions)
            }
            for index, future in enumerate(as_completed(futures), start=1):
                partition = futures[future]
                completed[partition] = future.result()
                print(
                    f"completed evaluation partition {index}/{len(jobs)}: {partition}",
                    flush=True,
                )
        parts = [completed[partition] for partition in partitions]
        frame = pd.concat([part[0] for part in parts], ignore_index=True)
        tasks_frame = pd.concat([part[1] for part in parts], ignore_index=True)
        return (frame, tasks_frame) if return_per_task else frame
    results: list[dict[str, object]] = []
    per_task: list[pd.DataFrame] = []
    for fold in sorted(tasks["fold"].unique()):
        if _partition is not None and _partition != ("cv", int(fold)):
            continue
        train_tasks = tasks.loc[tasks["fold"] != fold].copy()
        test_tasks = tasks.loc[tasks["fold"] == fold].copy()
        if train_tasks.empty or test_tasks.empty:
            continue
        train_aggregate = aggregate[aggregate["task_id"].isin(train_tasks["task_id"])]
        policies = build_policies(
            train_aggregate, strongest_model_id=strongest_model_id
        )
        table = RoutingTable.from_dataframe(
            train_aggregate, embedder=build_embedder(embedder_name)
        )
        router = KNNRouter(
            table,
            k=config.k,
            kappa=config.kappa,
            tau=config.tau,
            margin=config.ragu_margin,
            models=model_specs,
            trust_task_type=config.given_task_type,
            cache_queries=True,
        )
        router_choice = router_selections(router, test_tasks, model_ids)
        counts = {
            model_id: list(router_choice.values()).count(model_id)
            for model_id in model_ids
        }
        baselines = baseline_selections(
            test_tasks,
            policies,
            model_ids,
            router_counts=counts,
            seed=config.seed + int(fold),
        )
        oracle = oracle_selections(aggregate, test_tasks, model_ids)
        tuned_tau = select_tau(train_tasks, train_aggregate, model_specs, config, embedder_name)
        tuned_choice = router_selections(router, test_tasks, model_ids, tau=tuned_tau)
        results.append(
            {
                "split": "cv",
                "fold": int(fold),
                "policy": "router_tuned",
                "tau": tuned_tau,
                **evaluate_selections(aggregate, test_tasks, tuned_choice, model_ids, policies),
            }
        )
        gain, lambda_choice = _lambda_choice(
            router, train_tasks, train_aggregate, test_tasks, model_specs, config, policies, embedder_name
        )
        results.append(
            {
                "split": "cv",
                "fold": int(fold),
                "policy": "router_lambda",
                "tau": np.nan,
                "lambda_gain": gain,
                **evaluate_selections(aggregate, test_tasks, lambda_choice, model_ids, policies),
            }
        )
        knn_policies = (
            _knn_tuned_policies(
                table,
                train_tasks,
                train_aggregate,
                test_tasks,
                model_specs,
                config,
                policies,
                embedder_name,
            )
            if tune_knn
            else {}
        )
        for name, (selections, settings) in knn_policies.items():
            results.append(
                {
                    "split": "cv",
                    "fold": int(fold),
                    "policy": name,
                    **settings,
                    **evaluate_selections(aggregate, test_tasks, selections, model_ids, policies),
                }
            )
        for name, selections in {
            "router": router_choice,
            "router_tuned": tuned_choice,
            "router_lambda": lambda_choice,
            **{name: choice for name, (choice, _) in knn_policies.items()},
            **baselines,
            "oracle": oracle,
        }.items():
            per_task.append(
                _per_task_frame(
                    aggregate, test_tasks, selections, "cv", int(fold), name
                )
            )
        for tau in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
            tau_choice = router_selections(router, test_tasks, model_ids, tau=tau)
            metrics = evaluate_selections(
                aggregate, test_tasks, tau_choice, model_ids, policies
            )
            results.append(
                {
                    "split": "cv",
                    "fold": int(fold),
                    "policy": "router",
                    "tau": tau,
                    **metrics,
                }
            )
        for name, selections in baselines.items():
            metrics = evaluate_selections(
                aggregate, test_tasks, selections, model_ids, policies
            )
            results.append(
                {
                    "split": "cv",
                    "fold": int(fold),
                    "policy": name,
                    "tau": np.nan,
                    **metrics,
                }
            )
        metrics = evaluate_selections(
            aggregate, test_tasks, oracle, model_ids, policies
        )
        results.append(
            {
                "split": "cv",
                "fold": int(fold),
                "policy": "oracle",
                "tau": np.nan,
                **metrics,
            }
        )

    for train_tasks, test_tasks, dataset in leave_one_dataset_out(tasks) or []:
        if _partition is not None and _partition != ("lodo", dataset):
            continue
        train_aggregate = aggregate[aggregate["task_id"].isin(train_tasks["task_id"])]
        if train_aggregate.empty:
            continue
        policies = build_policies(
            train_aggregate, strongest_model_id=strongest_model_id
        )
        table = RoutingTable.from_dataframe(
            train_aggregate, embedder=build_embedder(embedder_name)
        )
        router = KNNRouter(
            table,
            k=config.k,
            kappa=config.kappa,
            tau=config.tau,
            margin=config.ragu_margin,
            models=model_specs,
            trust_task_type=config.given_task_type,
            cache_queries=True,
        )
        router_choice = router_selections(router, test_tasks, model_ids)
        counts = {
            model_id: list(router_choice.values()).count(model_id)
            for model_id in model_ids
        }
        baselines = baseline_selections(
            test_tasks, policies, model_ids, router_counts=counts, seed=config.seed
        )
        tuned_tau = select_tau(train_tasks, train_aggregate, model_specs, config, embedder_name)
        tuned_choice = router_selections(router, test_tasks, model_ids, tau=tuned_tau)
        results.append(
            {
                "split": f"lodo:{dataset}",
                "fold": -1,
                "policy": "router_tuned",
                "tau": tuned_tau,
                **evaluate_selections(aggregate, test_tasks, tuned_choice, model_ids, policies),
            }
        )
        gain, lambda_choice = _lambda_choice(
            router, train_tasks, train_aggregate, test_tasks, model_specs, config, policies, embedder_name
        )
        results.append(
            {
                "split": f"lodo:{dataset}",
                "fold": -1,
                "policy": "router_lambda",
                "tau": np.nan,
                "lambda_gain": gain,
                **evaluate_selections(aggregate, test_tasks, lambda_choice, model_ids, policies),
            }
        )
        knn_policies = (
            _knn_tuned_policies(
                table,
                train_tasks,
                train_aggregate,
                test_tasks,
                model_specs,
                config,
                policies,
                embedder_name,
            )
            if tune_knn
            else {}
        )
        for name, (selections, settings) in knn_policies.items():
            results.append(
                {
                    "split": f"lodo:{dataset}",
                    "fold": -1,
                    "policy": name,
                    **settings,
                    **evaluate_selections(aggregate, test_tasks, selections, model_ids, policies),
                }
            )
        for name, selections in {
            "router": router_choice,
            "router_tuned": tuned_choice,
            "router_lambda": lambda_choice,
            **{name: choice for name, (choice, _) in knn_policies.items()},
            **baselines,
        }.items():
            per_task.append(
                _per_task_frame(
                    aggregate, test_tasks, selections, f"lodo:{dataset}", -1, name
                )
            )
        for tau in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
            tau_choice = router_selections(router, test_tasks, model_ids, tau=tau)
            metrics = evaluate_selections(
                aggregate, test_tasks, tau_choice, model_ids, policies
            )
            results.append(
                {
                    "split": f"lodo:{dataset}",
                    "fold": -1,
                    "policy": "router",
                    "tau": tau,
                    **metrics,
                }
            )
        for name, selections in baselines.items():
            metrics = evaluate_selections(
                aggregate, test_tasks, selections, model_ids, policies
            )
            results.append(
                {
                    "split": f"lodo:{dataset}",
                    "fold": -1,
                    "policy": name,
                    "tau": np.nan,
                    **metrics,
                }
            )
    frame = pd.DataFrame(results)
    if return_per_task:
        tasks_frame = (
            pd.concat(per_task, ignore_index=True) if per_task else pd.DataFrame()
        )
        return frame, tasks_frame
    return frame


def _evaluate_cv_partition(
    job: tuple[
        pd.DataFrame,
        pd.DataFrame,
        list[ModelSpec],
        ExperimentConfig,
        str,
        str | None,
        bool,
        tuple[str, int | str],
    ],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    (
        aggregate,
        tasks,
        model_specs,
        config,
        embedder_name,
        strongest_model_id,
        tune_knn,
        partition,
    ) = job
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        return evaluate_cv(
            aggregate,
            tasks,
            model_specs,
            config,
            embedder_name=embedder_name,
            strongest_model_id=strongest_model_id,
            return_per_task=True,
            workers=1,
            tune_knn=tune_knn,
            _partition=partition,
        )


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return results
    metric_cols = [
        "quality",
        "mean_cost",
        "total_cost",
        "pgr",
        "strong_call_rate",
        "cheap_call_rate",
        "rci_dominated_fraction",
        "rci_quality_regret",
        "rci_cost_premium",
        "cost_vs_strongest",
        "decision_divergence",
        "cost_mape",
        "output_tokens_mae",
        "mean_latency_ms",
        "verified_rate",
        "escalation_rate",
        "false_accept_rate",
        "false_reject_rate",
    ]
    present =[column for column in metric_cols if column in results.columns]
    summary = (
        results.groupby(["split", "policy"], dropna=False)[present]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(str(part) for part in column if str(part) != "")
        if isinstance(column, tuple)
        else str(column)
        for column in summary.columns
    ]
    return summary


def bootstrap_summary(
    per_task: pd.DataFrame,
    samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    """Cluster bootstrap with the task as cluster.

    Each row is one task's pass rate over its 3-5 runs, so resampling tasks
    keeps the runs of a task together. CV folds are pooled: every task is
    tested exactly once.
    """
    rows = []
    for (split, policy), group in per_task.groupby(["split", "policy"], dropna=False):
        if group.empty:
            continue
        q_low, q_high = bootstrap_ci(
            group["pass_rate"], samples=samples, confidence=confidence, seed=seed
        )
        c_low, c_high = bootstrap_ci(
            group["mean_cost"], samples=samples, confidence=confidence, seed=seed
        )
        rows.append(
            {
                "split": split,
                "policy": policy,
                "quality_mean": float(group["pass_rate"].mean()),
                "quality_ci_low": q_low,
                "quality_ci_high": q_high,
                "cost_mean": float(group["mean_cost"].mean()),
                "cost_ci_low": c_low,
                "cost_ci_high": c_high,
                "tasks": int(group["pass_rate"].notna().sum()),
            }
        )
    return pd.DataFrame(rows)


def mcnemar_exact(solved_a: np.ndarray, solved_b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar on discordant pairs; returns (a_only, b_only, p)."""
    a_only = int(np.sum(solved_a & ~solved_b))
    b_only = int(np.sum(~solved_a & solved_b))
    if a_only + b_only == 0:
        return a_only, b_only, 1.0
    return a_only, b_only, float(binomtest(a_only, a_only + b_only, 0.5).pvalue)


def _wilcoxon_p(diff: np.ndarray) -> float:
    diff = diff[np.isfinite(diff)]
    if not np.any(diff != 0):
        return 1.0
    return float(wilcoxon(diff).pvalue)


def holm(p_values: Iterable[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    p = np.asarray(list(p_values), dtype=float)
    if p.size == 0:
        return p
    order = np.argsort(p)
    scaled = (p.size - np.arange(p.size)) * p[order]
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return adjusted


def paired_tests(
    per_task: pd.DataFrame,
    reference: str = "router",
    samples: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare ``reference`` against every other policy on the same tasks.

    Differences are reference minus other. ``solved`` means every run passed
    (pass_rate == 1), the binary view used by McNemar. Holm correction is
    applied per split across the compared policies.
    """
    rows = []
    for split, group in per_task.groupby("split"):
        ref = group.loc[group["policy"] == reference, ["task_id", "pass_rate", "mean_cost"]]
        if ref.empty:
            continue
        split_rows = []
        for policy, other in group.groupby("policy"):
            if policy == reference:
                continue
            pair = ref.merge(
                other[["task_id", "pass_rate", "mean_cost"]],
                on="task_id",
                suffixes=("_ref", "_other"),
            ).dropna()
            if pair.empty:
                continue
            q_ref = pair["pass_rate_ref"].to_numpy(dtype=float)
            q_other = pair["pass_rate_other"].to_numpy(dtype=float)
            c_ref = pair["mean_cost_ref"].to_numpy(dtype=float)
            c_other = pair["mean_cost_other"].to_numpy(dtype=float)
            q_diff, q_low, q_high = paired_bootstrap(q_ref, q_other, samples, seed)
            c_diff, c_low, c_high = paired_bootstrap(c_ref, c_other, samples, seed)
            ref_only, other_only, mcnemar_p = mcnemar_exact(
                q_ref >= 1.0 - 1e-9, q_other >= 1.0 - 1e-9
            )
            split_rows.append(
                {
                    "split": split,
                    "reference": reference,
                    "policy": policy,
                    "tasks": int(pair.shape[0]),
                    "quality_diff": q_diff,
                    "quality_diff_ci_low": q_low,
                    "quality_diff_ci_high": q_high,
                    "cost_diff": c_diff,
                    "cost_diff_ci_low": c_low,
                    "cost_diff_ci_high": c_high,
                    "wilcoxon_quality_p": _wilcoxon_p(q_ref - q_other),
                    "wilcoxon_cost_p": _wilcoxon_p(c_ref - c_other),
                    "solved_ref_only": ref_only,
                    "solved_other_only": other_only,
                    "mcnemar_p": mcnemar_p,
                }
            )
        if not split_rows:
            continue
        frame = pd.DataFrame(split_rows)
        for column in ("wilcoxon_quality_p", "wilcoxon_cost_p", "mcnemar_p"):
            frame[f"{column}_holm"] = holm(frame[column])
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


ABLATION_PRICE_RATIOS = (5.0, 20.0, 100.0)
# Trade-off rule p_hat - lambda * cost, with lambda = gain / (strongest model's
# native mean cost): switching to the strongest model must buy at least `gain`
# pass rate to pay for itself.
ABLATION_LAMBDA_GAINS = (0.05, 0.2, 0.5)


def price_scale_factors(aggregate: pd.DataFrame, ratio: float) -> pd.Series:
    """Per-model multipliers that make priciest/cheapest mean cost equal ``ratio``.

    Uses a power transform on model-level mean cost, so the price order of the
    models and their relative spacing on a log scale stay the same.
    """
    model_cost = aggregate.groupby("model_id")["mean_cost"].mean()
    positive = model_cost[model_cost > 0]
    if positive.size < 2 or positive.max() <= positive.min():
        return pd.Series(1.0, index=model_cost.index)
    c_min, c_max = float(positive.min()), float(positive.max())
    alpha = np.log(ratio) / np.log(c_max / c_min)
    return (model_cost.clip(lower=c_min) / c_min) ** (alpha - 1.0)


def scale_price_ratio(aggregate: pd.DataFrame, ratio: float) -> pd.DataFrame:
    factor = price_scale_factors(aggregate, ratio)
    scaled = aggregate.copy()
    scaled["mean_cost"] = scaled["mean_cost"] * scaled["model_id"].map(factor)
    return scaled


def scale_model_prices(models: list[ModelSpec], factor: pd.Series) -> list[ModelSpec]:
    # Same multipliers as scale_price_ratio, applied to the price sheet the router reads.
    scaled = []
    for model in models:
        f = float(factor.get(model.model_id, 1.0))
        reasoning = model.price_reasoning_per_mtok
        scaled.append(
            replace(
                model,
                price_input_per_mtok=model.price_input_per_mtok * f,
                price_output_per_mtok=model.price_output_per_mtok * f,
                price_reasoning_per_mtok=None if reasoning is None else reasoning * f,
                gpu_cost_per_second=model.gpu_cost_per_second * f,
            )
        )
    return scaled


def _hard_filter(router: KNNRouter, task: Task, model_ids: list[str]) -> list[str]:
    # Old Step 1: keep only models whose task-type prior already reaches tau.
    query = router.table.embedder.transform([render_prompt(task)])
    weights = router.task_type_weights(task, query)
    task_type = max(weights, key=weights.get) if weights else task.task_type
    prior = router.prior_quality
    if task_type not in prior.index:
        return model_ids
    row = prior.loc[task_type]
    candidates = [model_id for model_id in model_ids if model_id in row.index]
    keep = [model_id for model_id in candidates if row[model_id] >= router.tau]
    if keep:
        return keep
    return [str(row[candidates].idxmax())] if candidates else model_ids


def evaluate_ablations(
    aggregate: pd.DataFrame,
    tasks: pd.DataFrame,
    model_specs: list[ModelSpec],
    config: ExperimentConfig,
    embedder_name: str = "tfidf",
    strongest_model_id: str | None = None,
    price_ratios: Iterable[float] = ABLATION_PRICE_RATIOS,
    lambda_gains: Iterable[float] = ABLATION_LAMBDA_GAINS,
) -> pd.DataFrame:
    """Router variants on the same 5-fold CV split, at ``config.tau``.

    - ``base``: kNN + shrinkage on the uniform prompt (the proposed router).
    - ``knn_only``: kappa = 0, no shrinkage toward the task-type prior.
    - ``hard_filter``: task type removes models whose prior is below tau.
    - ``raw_prompt``: neighbours found on the dataset's original prompt text.
    - ``price_{r}x``: model costs rescaled to a priciest/cheapest ratio of r.
    - ``lambda_{g}`` and ``price_{r}x_lambda_{g}``: trade-off rule instead of
      tau, at native and rescaled prices (see ``ABLATION_LAMBDA_GAINS``).

    - ``given_task_type``: the router is told the true task type (upper bound).

    ``decision_divergence`` is the share of tasks whose chosen model differs
    from the ``reference`` variant: ``base`` for tau variants, the native-price
    ``lambda_{g}`` for rescaled lambda variants. Unless ``config.given_task_type``
    is set, every other variant guesses the task type with the classifier.
    """
    # ponytail: CV only and one tau; add LODO / tau sweep per variant if a variant looks promising.
    model_ids = [model.model_id for model in model_specs]
    strongest_model_id = strongest_model_id or config.strongest_model_id
    tasks = assign_folds(tasks, n_splits=config.folds, seed=config.seed)
    raw_prompts = tasks[["task_id", "prompt"]].astype(str)
    raw_aggregate = aggregate.drop(columns="prompt").merge(raw_prompts, on="task_id")
    # (name, cost frame, router options, reference variant for decision_divergence)
    variants: list[tuple[str, pd.DataFrame, dict[str, object], str]] = [
        ("base", aggregate, {}, "base"),
        ("neighbour_cost", aggregate, {"models": None}, "base"),
        ("knn_only", aggregate, {"kappa": 0.0}, "base"),
        ("hard_filter", aggregate, {"hard_filter": True}, "base"),
        ("raw_prompt", raw_aggregate, {"render_query": False}, "base"),
        # Upper bound: the router is told the true task type.
        ("given_task_type", aggregate, {"given_task_type": True}, "base"),
    ]
    scaled = {}
    for ratio in price_ratios:
        factor = price_scale_factors(aggregate, ratio)
        scaled[ratio] = (
            scale_price_ratio(aggregate, ratio),
            scale_model_prices(model_specs, factor),
        )
    variants += [
        (f"price_{ratio:g}x", frame, {"models": specs}, "base")
        for ratio, (frame, specs) in scaled.items()
    ]
    for gain in lambda_gains:
        native = f"lambda_{gain:g}"
        variants.append((native, aggregate, {"lam_gain": gain}, native))
        variants += [
            (
                f"price_{ratio:g}x_lambda_{gain:g}",
                frame,
                {"lam_gain": gain, "models": specs},
                native,
            )
            for ratio, (frame, specs) in scaled.items()
        ]
    rows: list[dict[str, object]] = []
    for fold in sorted(tasks["fold"].unique()):
        train_ids = tasks.loc[tasks["fold"] != fold, "task_id"]
        test_tasks = tasks.loc[tasks["fold"] == fold].copy()
        if train_ids.empty or test_tasks.empty:
            continue
        # lambda is fixed in USD from native prices, so rescaled prices can move decisions.
        native_policies = build_policies(
            aggregate[aggregate["task_id"].isin(train_ids)],
            strongest_model_id=strongest_model_id,
        )
        reference_cost = native_policies.mean_cost.get(native_policies.strongest, 0.0)
        choices: dict[str, dict[str, str]] = {}
        for name, frame, options, reference in variants:
            lam = None
            if "lam_gain" in options:
                if reference_cost <= 0:
                    continue
                lam = float(options["lam_gain"]) / reference_cost
            train_aggregate = frame[frame["task_id"].isin(train_ids)]
            indexed = frame.set_index(["task_id", "model_id"])
            actual_costs = indexed["mean_cost"].to_dict()
            actual_output = (
                indexed["mean_output_tokens"].to_dict()
                if "mean_output_tokens" in indexed.columns
                else {}
            )
            policies = build_policies(
                train_aggregate, strongest_model_id=strongest_model_id
            )
            router = KNNRouter(
                RoutingTable.from_dataframe(
                    train_aggregate, embedder=build_embedder(embedder_name)
                ),
                k=config.k,
                kappa=float(options.get("kappa", config.kappa)),
                tau=config.tau,
                margin=config.ragu_margin,
                render_query=bool(options.get("render_query", True)),
                lam=lam,
                models=options.get("models", model_specs),  # type: ignore[arg-type]
                trust_task_type=bool(
                    options.get("given_task_type", config.given_task_type)
                ),
                cache_queries=True,
            )
            choice: dict[str, str] = {}
            cost_errors: list[float] = []
            token_errors: list[float] = []
            for row in test_tasks.itertuples(index=False):
                task = Task.from_dict(row._asdict())
                allowed = (
                    _hard_filter(router, task, model_ids)
                    if options.get("hard_filter")
                    else model_ids
                )
                decision = router.predict(task, allowed_models=allowed)
                if decision.selected is not None:
                    choice[task.task_id] = decision.selected.model_id
                for prediction in decision.predictions:
                    key = (task.task_id, prediction.model_id)
                    actual_cost = actual_costs.get(key, np.nan)
                    if np.isfinite(actual_cost) and actual_cost > 0:
                        cost_errors.append(
                            abs(prediction.predicted_cost - actual_cost) / actual_cost
                        )
                    actual_tokens = actual_output.get(key, np.nan)
                    if np.isfinite(prediction.predicted_output_tokens) and np.isfinite(
                        actual_tokens
                    ):
                        token_errors.append(
                            abs(prediction.predicted_output_tokens - actual_tokens)
                        )
            choices[name] = choice
            reference_choice = choices.get(reference, {})
            metrics = evaluate_selections(
                frame, test_tasks, choice, model_ids, policies
            )
            strongest_cost = evaluate_selections(
                frame,
                test_tasks,
                {task_id: policies.strongest for task_id in choice},
                model_ids,
                policies,
            )["mean_cost"]
            changed = sum(
                1 for task_id, model_id in choice.items()
                if reference_choice.get(task_id) != model_id
            )
            rows.append(
                {
                    "split": "cv",
                    "fold": int(fold),
                    "policy": name,
                    "tau": config.tau if lam is None else np.nan,
                    "lambda_usd": lam if lam is not None else np.nan,
                    "reference": reference,
                    **metrics,
                    "cost_vs_strongest": (
                        metrics["mean_cost"] / strongest_cost
                        if strongest_cost > 0
                        else np.nan
                    ),
                    "decision_divergence": changed / max(len(choice), 1),
                    # Error of the router's per-model cost / length estimate vs the
                    # measured mean, over every test task x model (not just picks).
                    "cost_mape": float(np.mean(cost_errors)) if cost_errors else np.nan,
                    "output_tokens_mae": (
                        float(np.mean(token_errors)) if token_errors else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


VERIFIER_MODES = ("none", "ambiguous", "always")


def _escalation_chain(decision, max_escalations: int) -> list[str]:
    # Selected model first, then the cheapest eligible models with higher p_hat.
    selected = decision.selected
    stronger = sorted(
        (
            item
            for item in decision.predictions
            if item.constraints_ok
            and item.model_id != selected.model_id
            and item.predicted_quality > selected.predicted_quality
        ),
        key=lambda item: (item.predicted_cost, -item.predicted_quality),
    )
    return [selected.model_id] + [item.model_id for item in stronger[:max_escalations]]


def evaluate_verifier(
    runs: pd.DataFrame,
    aggregate: pd.DataFrame,
    tasks: pd.DataFrame,
    model_specs: list[ModelSpec],
    config: ExperimentConfig,
    embedder_name: str = "tfidf",
    strongest_model_id: str | None = None,
    max_escalations: int = 1,
    tune_knn: bool = False,
) -> pd.DataFrame:
    """Offline replay of Step 5 (execution verifier) on the logged runs.

    For every test task and every logged run index r, the router's model is
    tried with run r. In ``ambiguous`` mode it is checked only when p_hat is
    within ``ragu_margin`` of tau; in ``always`` mode every time. A check
    accepts when the run compiled and passed the sample tests (the hidden full
    tests are never looked at). A rejection escalates to the next model in the
    chain; the last model's answer is used unchecked. Cost and latency add up
    over every attempt. ``none`` is the router without verification.

    false_accept_rate: accepted checks whose full tests failed.
    false_reject_rate: rejected checks whose full tests would have passed.
    """
    # ponytail: reuses logged runs, so no new generations; coupling by run index is
    # fine because runs are independent draws.
    model_ids = [model.model_id for model in model_specs]
    strongest_model_id = strongest_model_id or config.strongest_model_id
    tasks = assign_folds(tasks, n_splits=config.folds, seed=config.seed)
    log = runs.set_index(["task_id", "model_id", "run_id"]).sort_index()
    run_ids = sorted(int(value) for value in runs["run_id"].unique())
    rows: list[dict[str, object]] = []
    for fold in sorted(tasks["fold"].unique()):
        train_ids = tasks.loc[tasks["fold"] != fold, "task_id"]
        test_tasks = tasks.loc[tasks["fold"] == fold].copy()
        if train_ids.empty or test_tasks.empty:
            continue
        train_aggregate = aggregate[aggregate["task_id"].isin(train_ids)]
        policies = build_policies(train_aggregate, strongest_model_id=strongest_model_id)
        train_tasks = tasks.loc[tasks["fold"] != fold]
        fold_config = (
            select_knn(train_tasks, train_aggregate, model_specs, config, embedder_name)
            if tune_knn
            else config
        )
        router = KNNRouter(
            RoutingTable.from_dataframe(
                train_aggregate, embedder=build_embedder(embedder_name)
            ),
            k=fold_config.k,
            kappa=fold_config.kappa,
            tau=config.tau,
            margin=config.ragu_margin,
            models=model_specs,
            trust_task_type=config.given_task_type,
            cache_queries=True,
        )
        # Same tuned tau as the router_tuned policy, chosen on training tasks only.
        router.tau = select_tau(
            train_tasks, train_aggregate, model_specs, fold_config, embedder_name
        )
        decisions = {}
        for row in test_tasks.itertuples(index=False):
            task = Task.from_dict(row._asdict())
            decision = router.predict(task, allowed_models=model_ids)
            if decision.selected is not None:
                decisions[task.task_id] = decision
        for mode in VERIFIER_MODES:
            quality, cost, latency = [], [], []
            checks = escalations = attempts_total = 0
            accepted = false_accept = rejected = false_reject = 0
            strong_calls = 0
            for task_id, decision in decisions.items():
                verify = mode == "always" or (mode == "ambiguous" and decision.ambiguous)
                chain = (
                    _escalation_chain(decision, max_escalations)
                    if verify
                    else [decision.selected.model_id]
                )
                task_quality, task_cost, task_latency = [], [], []
                for run_id in run_ids:
                    spent = spent_ms = 0.0
                    passed = False
                    for position, model_id in enumerate(chain):
                        key = (task_id, model_id, run_id)
                        if key not in log.index:
                            continue
                        record = log.loc[key]
                        if isinstance(record, pd.DataFrame):
                            record = record.iloc[0]
                        attempts_total += 1
                        spent += float(record["cost_usd"])
                        spent_ms += float(record.get("total_latency_ms", 0.0))
                        full_ok = bool(record["full_tests_ok"])
                        passed = full_ok
                        if model_id == policies.strongest:
                            strong_calls += 1
                        if position == len(chain) - 1:
                            break
                        checks += 1
                        if bool(record["compile_ok"]) and bool(record["sample_tests_ok"]):
                            accepted += 1
                            false_accept += int(not full_ok)
                            break
                        rejected += 1
                        false_reject += int(full_ok)
                        escalations += 1
                    task_quality.append(float(passed))
                    task_cost.append(spent)
                    task_latency.append(spent_ms)
                quality.append(float(np.mean(task_quality)) if task_quality else np.nan)
                cost.append(float(np.mean(task_cost)) if task_cost else np.nan)
                latency.append(float(np.mean(task_latency)) if task_latency else np.nan)
            replays = max(len(decisions) * len(run_ids), 1)
            q_cheap = policies.mean_quality.get(policies.cheapest, 0.0)
            q_strong = policies.mean_quality.get(policies.strongest, 1.0)
            mean_quality = float(np.nanmean(quality)) if quality else 0.0
            rows.append(
                {
                    "split": "cv",
                    "fold": int(fold),
                    "policy": f"verifier_{mode}",
                    "tau": router.tau,
                    "quality": mean_quality,
                    "mean_cost": float(np.nanmean(cost)) if cost else 0.0,
                    "mean_latency_ms": float(np.nanmean(latency)) if latency else 0.0,
                    "pgr": (mean_quality - q_cheap) / (q_strong - q_cheap)
                    if q_strong > q_cheap
                    else 0.0,
                    "strong_call_rate": strong_calls / max(attempts_total, 1),
                    "verified_rate": checks / replays,
                    "escalation_rate": escalations / replays,
                    "false_accept_rate": false_accept / accepted if accepted else np.nan,
                    "false_reject_rate": false_reject / rejected if rejected else np.nan,
                }
            )
    return pd.DataFrame(rows)
