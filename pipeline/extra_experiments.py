"""Follow-up analyses on a finished run directory (no new generation).

python -m pipeline.extra_experiments runs/full1 --strongest qwen3.8-27b

cascade.csv: replay of "try a cheap model, escalate when sample tests fail".
length_prediction.csv: output-length predictors, 5-fold, grouped by source problem.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import RidgeCV

from .config import load_experiment, load_models
from .datasets import load_tasks
from .evaluate import (
    GAIN_GRID,
    _per_task_frame,
    _selected_rows,
    _wilcoxon_p,
    aggregate_runs,
    apgr_curve,
    assign_folds,
    bootstrap_ci,
    build_policies,
    evaluate_selections,
    mcnemar_exact,
    paired_bootstrap,
    router_selections,
)
from .router import KNNRouter, RoutingTable, build_embedder
from .run import evaluate_saved_runs, load_runs
from .schema import Task

# Only these task types have sample tests that can reject a wrong answer; the
# others (CRUXEval, DS-1000) only check the answer's format.
REAL_SAMPLE_TYPES = {"function_writing", "bug_fixing", "algorithm"}

# Primary Balanced Monotonic API Pricing, USD per 1M tokens (input, output).
# Scales strictly monotonically with model parameter size (1x / 3x / 10x / 30x),
# calibrated to OpenRouter / Alibaba DashScope compact-model market tiers.
API_PRICE_DATE = "2026-12-01"
API_PRICE_SOURCE = "Balanced Monotonic API Tier (1x/3x/10x market scaling)"
API_PRICE_SOURCE_URL = "pipeline/configs/models_balanced_api.yaml"
API_PRICES = {
    "qwen3.8-27b": (1.50, 4.50),
    "qwen3-8b": (0.50, 1.50),
    "qwen3-4b": (0.15, 0.45),
    "qwen3-4b-original": (0.15, 0.45),
    "qwen3-1.7b": (0.05, 0.15),
    "phi-4-mini": (0.12, 0.36),
}

# Historical inverted catalog snapshot (Featherless 2026-11-11, where 1.7B/4B were priced
# above 8B). Retained strictly as a legacy anomaly reference.
FEATHERLESS_LEGACY_API_PRICES = {
    "qwen3.8-27b": (0.40, 3.00),
    "qwen3-8b": (0.117, 0.455),
    "qwen3-4b": (0.40, 0.80),
    "qwen3-4b-original": (0.40, 0.80),
    "qwen3-1.7b": (0.32, 1.60),
    "phi-4-mini": (0.32, 1.40),
}
API_PRICE_PAGES = {
    "qwen3.8-27b": "pipeline/configs/models_balanced_api.yaml#qwen3.8-27b",
    "qwen3-8b": "pipeline/configs/models_balanced_api.yaml#qwen3-8b",
    "qwen3-4b": "pipeline/configs/models_balanced_api.yaml#qwen3-4b",
    "qwen3-4b-original": "pipeline/configs/models_balanced_api.yaml#qwen3-4b-original",
    "qwen3-1.7b": "pipeline/configs/models_balanced_api.yaml#qwen3-1.7b",
    "phi-4-mini": "pipeline/configs/models_balanced_api.yaml#phi-4-mini",
}
SWEEP_GAINS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 20.0)
CPT_TARGETS = (0.5, 0.8, 0.9)
PRICE_RATIOS = (0.5, 1.0, 4.0)
# Modal Function rate (2026-11-10), matching modal_exec.py: 1 physical core + 4 GiB.
CPU_USD_PER_SECOND = 0.0000131 + 4 * 0.00000222


def replay_chain(runs: pd.DataFrame, chain: list[str]) -> pd.DataFrame:
    """Per task x run outcome of trying ``chain`` in order; the last model is final."""
    wide = runs.assign(
        accepted=runs["compile_ok"].astype(bool) & runs["sample_tests_ok"].astype(bool)
    ).pivot_table(
        index=["task_id", "run_id"],
        columns="model_id",
        values=["accepted", "full_tests_ok", "cost_usd"],
        aggfunc="first",
    )
    active = pd.Series(True, index=wide.index)
    passed = pd.Series(False, index=wide.index)
    cost = pd.Series(0.0, index=wide.index)
    escalated = pd.Series(False, index=wide.index)
    for position, model in enumerate(chain):
        cost = cost.where(~active, cost + wide[("cost_usd", model)].astype(float))
        final = position == len(chain) - 1
        accepted = wide[("accepted", model)].astype(bool) | final
        passed = passed.where(~(active & accepted), wide[("full_tests_ok", model)].astype(bool))
        active = active & ~accepted
        escalated = escalated | active
    return pd.DataFrame({"passed": passed, "cost": cost, "escalated": escalated}).reset_index()


def _per_task(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby("task_id")[["passed", "cost", "escalated"]].mean()


def cascade_table(run_dir: Path, strongest: str) -> pd.DataFrame:
    runs = pd.read_json(run_dir / "runs.jsonl", lines=True)
    types = runs.groupby("task_id")["task_type"].first()
    picks = pd.read_csv(run_dir / "per_task.csv")
    picks = picks[(picks["split"] == "cv") & (picks["policy"] == "router_knn_lambda")]
    router_pick = picks.set_index("task_id")["model_id"]
    direct = _per_task(replay_chain(runs, [strongest]))
    real = types.index[types.isin(REAL_SAMPLE_TYPES)]
    models = sorted(runs["model_id"].unique())
    policies: dict[str, pd.DataFrame] = {"strongest": direct}

    def chain_name(chain: list[str]) -> str:
        return ">".join(model.replace("qwen", "q") for model in chain)

    cheap = [m for m in models if m != strongest and "phi" not in m]
    chains = [[m, strongest] for m in cheap]
    chains.append(sorted(cheap, key=lambda m: runs[runs.model_id == m].cost_usd.mean()) + [strongest])
    routed = pd.concat(
        [
            _per_task(replay_chain(runs[runs["task_id"].isin(ids.index)], [model]))
            for model, ids in router_pick.groupby(router_pick)
        ]
    )
    for chain in chains:
        full = _per_task(replay_chain(runs, chain))
        policies[f"cascade {chain_name(chain)}"] = full
        policies[f"typed {chain_name(chain)}"] = pd.concat(
            [full[full.index.isin(real)], direct[~direct.index.isin(real)]]
        )
        policies[f"typed+router {chain_name(chain)}"] = pd.concat(
            [full[full.index.isin(real)], routed[~routed.index.isin(real)]]
        )
    # Chain chosen per fold on training tasks only, so no test-set selection:
    # within 1 point of the best training quality, the cheapest wins.
    tasks = pd.DataFrame([task.to_dict() for task in load_tasks(run_dir / "tasks.jsonl")])
    folded = assign_folds(tasks, n_splits=5, seed=42).set_index("task_id")["fold"]
    typed = {name: frame for name, frame in policies.items() if name.startswith("typed ")}
    pieces, chosen = [], []
    for fold in sorted(folded.unique()):
        train = folded.index[folded != fold]
        test = folded.index[folded == fold]
        scores = {
            name: frame[frame.index.isin(train)][["passed", "cost"]].mean()
            for name, frame in typed.items()
        }
        best = max(row["passed"] for row in scores.values())
        eligible = [name for name, row in scores.items() if row["passed"] >= best - 0.01]
        pick = min(eligible, key=lambda name: scores[name]["cost"])
        chosen.append(pick)
        pieces.append(typed[pick][typed[pick].index.isin(test)])
    policies["typed nested"] = pd.concat(pieces)
    print("nested chains per fold:", chosen)
    rows = []
    base = direct.sort_index()
    for name, frame in policies.items():
        frame = frame.sort_index()
        low, high = bootstrap_ci(frame["passed"])
        _, _, p_mcnemar = mcnemar_exact(
            frame["passed"].to_numpy() >= 1 - 1e-9, base["passed"].to_numpy() >= 1 - 1e-9
        )
        rows.append(
            {
                "policy": name,
                "quality": frame["passed"].mean(),
                "ci_low": low,
                "ci_high": high,
                "cost_1k": frame["cost"].mean() * 1000,
                "cost_vs_strongest": frame["cost"].mean() / base["cost"].mean(),
                "escalation_rate": frame["escalated"].mean(),
                "quality_diff": frame["passed"].mean() - base["passed"].mean(),
                "wilcoxon_p": _wilcoxon_p(frame["passed"].to_numpy() - base["passed"].to_numpy()),
                "mcnemar_p": p_mcnemar,
            }
        )
    return pd.DataFrame(rows)


def length_table(run_dir: Path, embedder_name: str = "tfidf") -> pd.DataFrame:
    aggregate = pd.read_csv(run_dir / "aggregate.csv")
    tasks = pd.DataFrame([task.to_dict() for task in load_tasks(run_dir / "tasks.jsonl")])
    folded = assign_folds(tasks, n_splits=5, seed=42).set_index("task_id")
    prompts = aggregate.groupby("task_id")["prompt"].first()
    ids = list(prompts.index)
    embedder = build_embedder(embedder_name)
    errors: dict[str, list[tuple[float, float]]] = {}

    def record(name: str, predicted: np.ndarray, actual: np.ndarray) -> None:
        errors.setdefault(name, []).extend(zip(predicted.tolist(), actual.tolist()))

    for fold in sorted(folded["fold"].unique()):
        train_ids = [i for i in ids if folded.loc[i, "fold"] != fold]
        test_ids = [i for i in ids if folded.loc[i, "fold"] == fold]
        x_train = embedder.fit_transform([prompts[i] for i in train_ids])
        x_test = embedder.transform([prompts[i] for i in test_ids])
        extra_train = np.log1p([len(prompts[i]) for i in train_ids])[:, None]
        extra_test = np.log1p([len(prompts[i]) for i in test_ids])[:, None]
        similarity = x_test @ x_train.T
        order = np.argsort(-similarity, axis=1)[:, :5]
        for model, group in aggregate.groupby("model_id"):
            tokens = group.set_index("task_id")["mean_output_tokens"]
            y_train = tokens.reindex(train_ids).to_numpy(dtype=float)
            y_test = tokens.reindex(test_ids).to_numpy(dtype=float)
            record("mean per model", np.full_like(y_test, y_train.mean()), y_test)
            types_train = pd.Series(y_train, index=folded.loc[train_ids, "task_type"].to_numpy())
            by_type = types_train.groupby(level=0).mean()
            record(
                "mean per task type",
                folded.loc[test_ids, "task_type"].map(by_type).to_numpy(dtype=float),
                y_test,
            )
            weights = np.maximum(np.take_along_axis(similarity, order, axis=1), 1e-6)
            record("kNN (router)", (y_train[order] * weights).sum(1) / weights.sum(1), y_test)
            ridge = RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0)).fit(
                np.hstack([x_train, extra_train]), np.log1p(y_train)
            )
            record(
                "ridge on embedding + prompt length",
                np.expm1(ridge.predict(np.hstack([x_test, extra_test]))).clip(1.0),
                y_test,
            )
    rows = []
    for name, pairs in errors.items():
        predicted, actual = np.array(pairs).T
        rows.append(
            {
                "method": name,
                "embedder": embedder_name,
                "mae_tokens": float(np.abs(predicted - actual).mean()),
                "mape": float((np.abs(predicted - actual) / np.maximum(actual, 1.0)).mean()),
                "median_ape": float(np.median(np.abs(predicted - actual) / np.maximum(actual, 1.0))),
            }
        )
    return pd.DataFrame(rows)


def truncation_cause(text: str) -> str:
    """Why an answer hit max_tokens: a loop, reasoning with no code yet, or just long."""
    tail = text[-800:]
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    if lines and Counter(lines).most_common(1)[0][1] >= 5:
        return "repeat"
    if text.count(text[-60:]) >= 4 or re.search(r"(.{10,80}?)\1{3,}", tail, flags=re.S):
        return "repeat"
    return "long" if "```" in text else "no_code"


def truncation_table(run_dir: Path) -> pd.DataFrame:
    runs = pd.read_json(run_dir / "runs.jsonl", lines=True)
    runs["truncated"] = runs["error"].fillna("").str.startswith("truncated")
    runs["cause"] = ""
    hit = runs["truncated"]

    def read_output(path: str) -> str:
        output = Path(path)
        if not output.is_file():
            # Imported Windows runs keep their original path; resolve it within the mounted run.
            parts = Path(path.replace("\\", "/")).parts
            if run_dir.name in parts:
                output = run_dir.joinpath(*parts[parts.index(run_dir.name) + 1 :])
        if not output.resolve().is_relative_to(run_dir.resolve()):
            raise ValueError(f"raw output path is outside the run directory: {path}")
        return output.read_text(encoding="utf-8")

    runs.loc[hit, "cause"] = [
        truncation_cause(read_output(path))
        for path in runs.loc[hit, "raw_output_path"]
    ]
    rows = []
    for keys, group in [
        *runs.groupby(["model_id", "task_type"]),
        *((("all", task_type), group) for task_type, group in runs.groupby("task_type")),
        *(((model, "all"), group) for model, group in runs.groupby("model_id")),
    ]:
        cut = group[group["truncated"]]
        rest = group[~group["truncated"]]
        rows.append(
            {
                "model_id": keys[0],
                "task_type": keys[1],
                "samples": len(group),
                "truncated_rate": group["truncated"].mean(),
                "pass_rate": group["full_tests_ok"].mean(),
                "pass_when_truncated": cut["full_tests_ok"].mean(),
                "pass_when_finished": rest["full_tests_ok"].mean(),
                **{
                    f"cause_{cause}": (cut["cause"] == cause).mean()
                    for cause in ("repeat", "no_code", "long")
                },
            }
        )
    return pd.DataFrame(rows)


def api_price(model_id: str) -> tuple[float, float]:
    return API_PRICES[model_id.removesuffix("-think")]


def gpu_cost_table(run_dir: Path) -> pd.DataFrame:
    """GPU seconds per request and both cost versions, per model and task type.

    gpu_seconds = generate_seconds of the batch x output tokens of this sample /
    all output tokens in the batch. Model load is left out. gpu_usd is that times
    the GPU list price; api_usd is prompt and output tokens times the public price.
    """
    runs = pd.read_json(run_dir / "runs.jsonl", lines=True)
    prices = runs["model_id"].map(api_price)
    runs["gpu_seconds"] = runs["total_latency_ms"] / 1000.0
    runs["api_usd"] = (
        runs["prompt_tokens"] * prices.str[0] + runs["output_tokens"] * prices.str[1]
    ) / 1_000_000
    frame = (
        runs.groupby(["model_id", "task_type"])
        .agg(
            samples=("task_id", "size"),
            prompt_tokens=("prompt_tokens", "mean"),
            output_tokens=("output_tokens", "mean"),
            gpu_seconds=("gpu_seconds", "mean"),
            gpu_usd_per_1k=("cost_usd", lambda cost: cost.mean() * 1000),
            api_usd_per_1k=("api_usd", lambda cost: cost.mean() * 1000),
        )
        .reset_index()
    )
    return frame


def api_cost_view(run_dir: Path, output: Path) -> None:
    """Copy a run with cost_usd replaced by tokens x public price."""
    output.mkdir(parents=True, exist_ok=True)
    with (run_dir / "runs.jsonl").open(encoding="utf-8") as source, (
        output / "runs.jsonl"
    ).open("w", encoding="utf-8", newline="\n") as target:
        for line in source:
            row = json.loads(line)
            price_in, price_out = api_price(row["model_id"])
            row["cost_usd"] = (
                row["prompt_tokens"] * price_in + row["output_tokens"] * price_out
            ) / 1_000_000
            row["cost_source"] = "api_tokens"
            row["hosting"] = "api"
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    spec = yaml.safe_load((run_dir / "models.yaml").read_text(encoding="utf-8"))
    for model in spec["models"]:
        model["hosting"] = "api"
        model["price_input_per_mtok"], model["price_output_per_mtok"] = api_price(model["model_id"])
        model["price_source_url"] = API_PRICE_PAGES[model["model_id"].removesuffix("-think")]
        model["gpu_cost_per_second"] = 0.0
    spec["price_snapshot_date"] = API_PRICE_DATE
    spec["price_source"] = API_PRICE_SOURCE
    spec["price_source_url"] = API_PRICE_SOURCE_URL
    (output / "models.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    for name in ("tasks.jsonl", "experiment.yaml"):
        shutil.copy(run_dir / name, output / name)


def lambda_sweep(run_dir: Path, strongest: str, embedder_name: str) -> pd.DataFrame:
    """Cost vs quality of the lambda rule, one test-fold point per gain, then averaged."""
    config = load_experiment(run_dir / "experiment.yaml")
    models = load_models(run_dir / "models.yaml")
    model_ids = [model.model_id for model in models]
    aggregate = aggregate_runs(load_runs(run_dir / "runs.jsonl"), load_tasks(run_dir / "tasks.jsonl"))
    tasks = pd.DataFrame([task.to_dict() for task in load_tasks(run_dir / "tasks.jsonl")])
    folded = assign_folds(tasks, n_splits=config.folds, seed=config.seed)
    results = pd.read_csv(run_dir / "results.csv")
    tuned = results[(results["split"] == "cv") & (results["policy"] == "router_knn_lambda")]
    means = aggregate.groupby("model_id")["mean_cost"].mean()
    strongest_cost, cheapest_cost = means[strongest], means.min()
    rows = []
    for fold in sorted(folded["fold"].unique()):
        train, test = folded[folded["fold"] != fold], folded[folded["fold"] == fold]
        train_aggregate = aggregate[aggregate["task_id"].isin(train["task_id"])]
        policies = build_policies(train_aggregate, strongest_model_id=strongest)
        # k and kappa as nested validation picked them for this fold.
        settings = tuned[tuned["fold"] == fold].iloc[0]
        router = KNNRouter(
            RoutingTable.from_dataframe(train_aggregate, embedder=build_embedder(embedder_name)),
            k=int(settings["knn_k"]),
            kappa=float(settings["knn_kappa"]),
            tau=config.tau,
            margin=config.ragu_margin,
            models=models,
            trust_task_type=config.given_task_type,
            quality_model=config.quality_model,
        )
        reference = policies.mean_cost[strongest]
        for gain in SWEEP_GAINS:
            router.lam = gain / reference
            choice = router_selections(router, test, model_ids)
            metrics = evaluate_selections(aggregate, test, choice, model_ids, policies)
            rows.append({"gain": gain, **metrics})
    curve = pd.DataFrame(rows).groupby("gain", as_index=False)[
        ["quality", "mean_cost", "pgr", "strong_call_rate"]
    ].mean()
    curve["cost_vs_strongest"] = curve["mean_cost"] / strongest_cost
    curve["cost_position"] = (curve["mean_cost"] - cheapest_cost) / (strongest_cost - cheapest_cost)
    return curve


def sweep_summary(curve: pd.DataFrame) -> pd.DataFrame:
    """APGR and CPT over strong-model calls (as in RouteLLM) and over cost."""
    rows = []
    for axis, column in (("strong_call_rate", "strong_call_rate"), ("cost", "cost_position")):
        frame = pd.DataFrame({"strong_call_rate": curve[column].clip(0, 1), "pgr": curve["pgr"]})
        row: dict[str, float | str] = {"axis": axis, "apgr": apgr_curve(frame)[0]}
        for target in CPT_TARGETS:
            row[f"cpt_{int(target * 100)}"] = apgr_curve(frame, target_pgr=target)[1]
        rows.append(row)
    return pd.DataFrame(rows)


def plot_curves(
    dirs: dict[str, Path], strongest: str, path: Path, joint: dict[str, Path] | None = None
) -> None:
    """``joint``: title -> joint_policy summary csv, drawn as a second curve."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(dirs), figsize=(11, 4.6), sharey=True, squeeze=False)
    axes = axes[0]
    for axis, (title, run_dir) in zip(axes, dirs.items()):
        if joint and title in joint:
            table = pd.read_csv(joint[title])
            sweep = table[table["policy"] == "joint_sweep"].sort_values("gain")
            axis.plot(
                sweep["cost_vs_strongest"], sweep["quality"], color="#15803d", linewidth=2,
                marker="^", markersize=5, label="Joint: model + cascade (sweep λ)",
            )
            nested = table.set_index("policy").loc["joint_lambda"]
            axis.scatter(
                nested["cost_vs_strongest"], nested["quality"], color="#15803d", s=90,
                marker="*", zorder=5, label="Joint, g nested",
            )
        curve = pd.read_csv(run_dir / "lambda_sweep.csv")
        singles = pd.read_csv(run_dir / "aggregate.csv").groupby("model_id")[
            ["pass_rate", "mean_cost"]
        ].mean()
        base = singles.loc[strongest, "mean_cost"]
        axis.plot(
            curve["cost_vs_strongest"], curve["quality"], color="#2a78d6", linewidth=2,
            marker="o", markersize=5, label="Router (sweep λ)",
        )
        axis.scatter(
            singles["mean_cost"] / base, singles["pass_rate"], color="#52514e", s=42,
            marker="s", zorder=3, label="Satu model saja",
        )
        for model, row in singles.iterrows():
            axis.annotate(
                model.replace("qwen3.8-", "").replace("qwen3-", "").replace("phi-4-mini", "phi"),
                (row["mean_cost"] / base, row["pass_rate"]),
                textcoords="offset points", xytext=(6, -11), fontsize=8, color="#52514e",
            )
        cascade = pd.read_csv(run_dir / "cascade.csv").set_index("policy").loc["typed nested"]
        axis.scatter(
            cascade["cost_vs_strongest"], cascade["quality"], color="#c2410c", s=70, marker="D",
            zorder=4, label="Cascade typed",
        )
        axis.set_title(title, fontsize=11, loc="left")
        axis.set_xlabel(f"Biaya relatif terhadap {strongest}")
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Pass rate")
    axes[0].legend(frameon=False, loc="lower right", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=160)


def chain_rows(runs: pd.DataFrame, aggregate: pd.DataFrame, strongest: str) -> pd.DataFrame:
    """Each cheap model > strongest as a pseudo-model, on REAL_SAMPLE_TYPES tasks only.

    Pass rate and mean cost per task are replay_chain over the logged runs, so the
    router can estimate a chain's Q and C from neighbours like a model's.
    """
    real = runs[runs["task_type"].isin(REAL_SAMPLE_TYPES)]
    meta = aggregate.groupby("task_id")[["dataset", "task_type", "prompt"]].first()
    frames = []
    for model in sorted(set(runs["model_id"]) - {strongest}):
        chain = _per_task(replay_chain(real, [model, strongest]))
        frames.append(
            meta.loc[chain.index].assign(
                model_id=f"{model}>{strongest}",
                pass_rate=chain["passed"],
                mean_cost=chain["cost"],
                escalation_rate=chain["escalated"],
            )
        )
    return pd.concat(frames).rename_axis("task_id").reset_index()


def _option_scores(
    router: KNNRouter, tasks: pd.DataFrame, model_ids: list[str], chains: list[str]
) -> dict[str, list[tuple[float, float, str]]]:
    # (p_hat, predicted cost, option) per task; chains only where sample tests exist.
    # Chains have no ModelSpec, so the router predicts their cost as the neighbours' mean.
    scores = {}
    for row in tasks.itertuples(index=False):
        task = Task.from_dict(row._asdict())
        allowed = model_ids + (chains if task.task_type in REAL_SAMPLE_TYPES else [])
        scores[task.task_id] = [
            (p.predicted_quality, p.predicted_cost, p.model_id)
            for p in router.predict(task, allowed_models=allowed).predictions
        ]
    return scores


def _pick(scores: dict, lam: float, drop: set[str] = frozenset()) -> dict[str, str]:
    # Same rule and tie-break as KNNRouter with lam set.
    return {
        task_id: max(
            (o for o in options if o[2] not in drop), key=lambda o: (o[0] - lam * o[1], -o[1], o[2])
        )[2]
        for task_id, options in scores.items()
    }


def joint_policy(
    run_dir: Path, strongest: str, embedder: str, price_factor: float = 1.0, sweep: bool = False
) -> pd.DataFrame:
    """Per-task CV rows of the plain lambda router and the joint (model or chain) policy.

    5-fold grouped CV as evaluate_cv. k and kappa per fold are the nested picks of
    router_knn_lambda in results.csv (scored on quality error only, so price-free); g is
    picked per policy by 3 inner folds of the training tasks (as _nested_select).
    ``price_factor`` multiplies the strongest model's price (logged cost and price sheet).
    """
    config = load_experiment(run_dir / "experiment.yaml")
    models = [
        replace(
            m,
            price_input_per_mtok=m.price_input_per_mtok * price_factor,
            price_output_per_mtok=m.price_output_per_mtok * price_factor,
            gpu_cost_per_second=m.gpu_cost_per_second * price_factor,
        )
        if m.model_id == strongest
        else m
        for m in load_models(run_dir / "models.yaml")
    ]
    model_ids = [m.model_id for m in models]
    runs = load_runs(run_dir / "runs.jsonl")
    runs.loc[runs["model_id"] == strongest, "cost_usd"] *= price_factor
    task_list = load_tasks(run_dir / "tasks.jsonl")
    aggregate = aggregate_runs(runs, task_list)
    joint = pd.concat([aggregate, chain_rows(runs, aggregate, strongest)], ignore_index=True)
    chains = sorted(set(joint["model_id"]) - set(model_ids))
    tasks = assign_folds(
        pd.DataFrame([t.to_dict() for t in task_list]), n_splits=config.folds, seed=config.seed
    )
    results = pd.read_csv(run_dir / "results.csv")
    tuned = results[(results["split"] == "cv") & (results["policy"] == "router_knn_lambda")]

    def router(ids: pd.Series, settings: pd.Series) -> KNNRouter:
        return KNNRouter(
            RoutingTable.from_dataframe(
                joint[joint["task_id"].isin(ids)], embedder=build_embedder(embedder)
            ),
            k=int(settings["knn_k"]),
            kappa=float(settings["knn_kappa"]),
            tau=config.tau,
            margin=config.ragu_margin,
            models=models,
            trust_task_type=config.given_task_type,
            quality_model=config.quality_model,
        )

    policies = {"router_knn_lambda": set(chains), "joint_lambda": set()}  # options dropped
    frames = []
    for fold in sorted(tasks["fold"].unique()):
        train, test = tasks[tasks["fold"] != fold], tasks[tasks["fold"] == fold]
        settings = tuned[tuned["fold"] == fold].iloc[0]
        train_strong = aggregate[aggregate["task_id"].isin(train["task_id"])]
        reference = train_strong.loc[train_strong["model_id"] == strongest, "mean_cost"].mean()
        inner = assign_folds(train, n_splits=3, seed=config.seed)
        inner_rows: dict[tuple[str, float], list[pd.DataFrame]] = {}
        for inner_fold in sorted(inner["fold"].unique()):
            held = inner[inner["fold"] == inner_fold]
            scores = _option_scores(
                router(inner.loc[inner["fold"] != inner_fold, "task_id"], settings),
                held, model_ids, chains,
            )
            for name, drop in policies.items():
                for gain in GAIN_GRID:
                    choice = _pick(scores, gain / reference, drop)
                    inner_rows.setdefault((name, gain), []).append(_selected_rows(joint, held, choice))
        scores = _option_scores(router(train["task_id"], settings), test, model_ids, chains)
        for name, drop in policies.items():
            means = {
                gain: pd.concat(inner_rows[(name, gain)]).mean(numeric_only=True)
                for gain in GAIN_GRID
            }
            floor = max(row["pass_rate"] for row in means.values()) - config.quality_tolerance
            gain = min(
                (g for g, row in means.items() if row["pass_rate"] >= floor),
                key=lambda g: (means[g]["mean_cost"], g),
            )
            choice = _pick(scores, gain / reference, drop)
            frames.append(_per_task_frame(joint, test, choice, "cv", int(fold), name).assign(gain=gain))
        strong = {task_id: strongest for task_id in test["task_id"].astype(str)}
        frames.append(_per_task_frame(joint, test, strong, "cv", int(fold), "strongest"))
        for gain in SWEEP_GAINS if sweep else ():
            choice = _pick(scores, gain / reference)
            frames.append(
                _per_task_frame(joint, test, choice, "cv", int(fold), "joint_sweep").assign(gain=gain)
            )
    return pd.concat(frames, ignore_index=True)


def joint_summary(per_task: pd.DataFrame) -> pd.DataFrame:
    """Quality, cost vs always-strongest, option shares, paired bootstrap vs strongest."""
    base = per_task[per_task["policy"] == "strongest"].set_index("task_id")
    is_sweep = per_task["policy"] == "joint_sweep"
    groups = [(policy, np.nan, group) for policy, group in per_task[~is_sweep].groupby("policy")]
    groups += [("joint_sweep", gain, group) for gain, group in per_task[is_sweep].groupby("gain")]
    rows = []
    for policy, gain, group in groups:
        folds = group.groupby("fold")["gain"].first() if "gain" in group else pd.Series(dtype=float)
        group = group.set_index("task_id")
        ref = base.loc[group.index]
        diff, low, high = paired_bootstrap(group["pass_rate"], ref["pass_rate"])
        _, cost_low, cost_high = paired_bootstrap(group["mean_cost"], ref["mean_cost"])
        shares = group["model_id"].value_counts(normalize=True)
        rows.append(
            {
                "policy": policy,
                "gain": gain,
                "gains_per_fold": "" if np.isfinite(gain) or folds.isna().all()
                else " ".join(f"{g:g}" for g in folds),
                "tasks": len(group),
                "quality": group["pass_rate"].mean(),
                "quality_diff_vs_strongest": diff,
                "diff_ci_low": low,
                "diff_ci_high": high,
                "wilcoxon_p": _wilcoxon_p((group["pass_rate"] - ref["pass_rate"]).to_numpy()),
                "cost_1k": group["mean_cost"].mean() * 1000,
                "cost_vs_strongest": group["mean_cost"].mean() / ref["mean_cost"].mean(),
                "cost_diff_ci_low": cost_low / ref["mean_cost"].mean(),
                "cost_diff_ci_high": cost_high / ref["mean_cost"].mean(),
                **{f"share {option}": share for option, share in shares.items()},
            }
        )
    frame = pd.DataFrame(rows)
    shares = sorted(c for c in frame.columns if c.startswith("share "))
    frame[shares] = frame[shares].fillna(0.0)
    return frame[[c for c in frame.columns if c not in shares] + shares]


def price_ratio_table(run_dir: Path, strongest: str, embedder: str) -> pd.DataFrame:
    assert 1.0 in PRICE_RATIOS
    rows = []
    for ratio in PRICE_RATIOS:
        summary = joint_summary(joint_policy(run_dir, strongest, embedder, price_factor=ratio))
        rows.append(summary[summary["policy"] != "joint_sweep"].assign(price_factor=ratio))
        print(f"price x{ratio:g}", flush=True)
    frame = pd.concat(rows, ignore_index=True)
    assert set(frame["price_factor"]) == set(PRICE_RATIOS)
    frame["cost_saving"] = 1 - frame["cost_vs_strongest"]
    return frame


def plot_price_ratio(table: pd.DataFrame, path: Path, strongest: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    styles = {
        "router_knn_lambda": ("#2a78d6", "o", "Router λ (model saja)"),
        "joint_lambda": ("#15803d", "^", "Joint: model + cascade"),
        "strongest": ("#52514e", "s", f"Selalu {strongest}"),
    }
    for policy, (color, marker, label) in styles.items():
        rows = table[table["policy"] == policy].sort_values("price_factor")
        for axis, column in zip(axes, ("cost_saving", "quality")):
            axis.plot(rows["price_factor"], rows[column], color=color, marker=marker, label=label)
    for axis, label in zip(axes, (f"Hemat biaya vs {strongest}", "Pass rate")):
        axis.set_xscale("log", base=2)
        axis.set_xlabel(f"Pengali harga {strongest} (r)")
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=160)


def sample_test_cost(run_dir: Path, samples: int = 300, seed: int = 42, executor=None) -> pd.DataFrame:
    """Measure sample-only execution on Modal; the full tests are removed."""
    config = load_experiment(run_dir / "experiment.yaml")
    runs = pd.read_json(run_dir / "runs.jsonl", lines=True)
    pick = runs[runs["task_type"].isin(REAL_SAMPLE_TYPES)].sample(samples, random_state=seed)
    tasks = {task.task_id: task for task in load_tasks(run_dir / "tasks.jsonl")}
    jobs = []
    for row in pick.itertuples(index=False):
        task = replace(tasks[row.task_id], tests=[])
        raw_path = Path(str(row.raw_output_path).replace("\\", "/"))
        if not raw_path.is_file():
            parts = raw_path.parts
            try:
                raw_path = run_dir.joinpath(*parts[parts.index("raw"):])
            except ValueError as exc:
                raise FileNotFoundError(row.raw_output_path) from exc
        text = raw_path.read_text(encoding="utf-8")
        jobs.append((task.to_dict(), text))
    from .modal_exec import execute_sample_tests

    measured = (executor or execute_sample_tests)(jobs, config.execution_timeout_seconds)
    rows = []
    for row, result in zip(pick.itertuples(index=False), measured):
        rows.append(
            {
                "task_id": row.task_id,
                "task_type": row.task_type,
                "model_id": row.model_id,
                "seconds": result["seconds"],
                "sample_ok": result["sample_ok"],
                "logged_sample_ok": bool(row.compile_ok) and bool(row.sample_tests_ok),
            }
        )
    return pd.DataFrame(rows)


def sample_test_summary(timings: pd.DataFrame, api_runs: pd.DataFrame) -> pd.DataFrame:
    """Per 1,000 checked answers: CPU-seconds and USD, next to API model cost per 1,000."""
    real = api_runs[api_runs["task_type"].isin(REAL_SAMPLE_TYPES)]
    rows = []
    for name, group in [("all", timings), *timings.groupby("task_type")]:
        seconds = group["seconds"]
        rows.append(
            {
                "group": name,
                "answers": len(group),
                "mean_s": seconds.mean(),
                "p50_s": seconds.median(),
                "p95_s": seconds.quantile(0.95),
                "cpu_s_per_1k": seconds.mean() * 1000,
                "cpu_usd_per_1k": seconds.mean() * 1000 * CPU_USD_PER_SECOND,
                "agrees_with_log": (group["sample_ok"] == group["logged_sample_ok"]).mean(),
            }
        )
    frame = pd.DataFrame(rows)
    model_cost = real.groupby("model_id")["cost_usd"].mean() * 1000
    for model, usd in model_cost.items():
        frame[f"api_usd_per_1k {model}"] = usd
    return frame


def mentor2_report(run_dir: Path, strongest: str, embedder: str, sample_test_executor=None) -> None:
    """API price from one source (primary), joint policy, price-ratio chart, test cost."""
    api_dir = run_dir.with_name(f"{run_dir.name}_api_featherless_{API_PRICE_DATE}")
    if not (api_dir / "results.csv").exists():
        api_cost_view(run_dir, api_dir)
        evaluate_saved_runs(
            api_dir / "runs.jsonl", api_dir / "tasks.jsonl", api_dir / "models.yaml",
            api_dir / "experiment.yaml", api_dir, embedder_name=embedder, light=True,
        )
    if not (api_dir / "cascade.csv").is_file():
        cascade_table(api_dir, strongest).to_csv(api_dir / "cascade.csv", index=False)
    if not (api_dir / "lambda_sweep.csv").is_file() or not (api_dir / "sweep_summary.csv").is_file():
        curve = lambda_sweep(api_dir, strongest, embedder)
        curve.to_csv(api_dir / "lambda_sweep.csv", index=False)
        sweep_summary(curve).to_csv(api_dir / "sweep_summary.csv", index=False)
    if (api_dir / "price_ratio.csv").is_file():
        ratios = pd.read_csv(api_dir / "price_ratio.csv")
    else:
        ratios = price_ratio_table(api_dir, strongest, embedder)
        ratios.to_csv(api_dir / "price_ratio.csv", index=False)
    if 1.0 not in set(ratios["price_factor"]):
        raise RuntimeError("price-ratio output must include the actual API price")
    joint_path = api_dir / "joint_policy_api.csv"
    if not joint_path.is_file():
        ratios[ratios["price_factor"] == 1.0].drop(
            columns=["price_factor", "cost_saving"]
        ).to_csv(joint_path, index=False)
    if not (api_dir / "cost_vs_quality.png").is_file():
        plot_curves(
            {"Biaya token x harga API": api_dir},
            strongest,
            api_dir / "cost_vs_quality.png",
            joint={"Biaya token x harga API": joint_path},
        )
    if not (api_dir / "price_ratio.png").is_file():
        plot_price_ratio(ratios, api_dir / "price_ratio.png", strongest)
    print(ratios.round(4).to_string(index=False), flush=True)
    api_runs = pd.read_json(api_dir / "runs.jsonl", lines=True)
    if not (api_dir / "request_latency.csv").is_file():
        api_runs.groupby("model_id")["total_latency_ms"].agg(
            requests="count", p50_ms="median", p95_ms=lambda values: values.quantile(0.95)
        ).to_csv(api_dir / "request_latency.csv")
    timing_path = api_dir / "sample_test_timing.csv"
    if timing_path.is_file():
        timings = pd.read_csv(timing_path)
    else:
        timings = sample_test_cost(run_dir, executor=sample_test_executor)
        timings.to_csv(timing_path, index=False)
    test_path = api_dir / "sample_test_cost.csv"
    if test_path.is_file():
        tests = pd.read_csv(test_path)
    else:
        tests = sample_test_summary(timings, api_runs)
        tests.to_csv(test_path, index=False)
    print(tests.round(6).to_string(index=False))


def mentor_report(run_dir: Path, strongest: str, embedder: str) -> None:
    truncation_table(run_dir).to_csv(run_dir / "truncation.csv", index=False)
    gpu_cost_table(run_dir).to_csv(run_dir / "gpu_seconds.csv", index=False)
    api_dir = run_dir.with_name(run_dir.name + "_api")
    if not (api_dir / "results.csv").exists():
        api_cost_view(run_dir, api_dir)
        evaluate_saved_runs(
            api_dir / "runs.jsonl",
            api_dir / "tasks.jsonl",
            api_dir / "models.yaml",
            api_dir / "experiment.yaml",
            api_dir,
            embedder_name=embedder,
            light=True,
        )
        cascade_table(api_dir, strongest).to_csv(api_dir / "cascade.csv", index=False)
    for target in (run_dir, api_dir):
        curve = lambda_sweep(target, strongest, embedder)
        curve.to_csv(target / "lambda_sweep.csv", index=False)
        summary = sweep_summary(curve)
        summary.to_csv(target / "sweep_summary.csv", index=False)
        print(target.name, curve.round(4).to_string(index=False), summary.round(3).to_string(index=False), sep="\n")
    plot_curves(
        {"Biaya waktu GPU": run_dir, "Biaya token x harga API publik": api_dir},
        strongest,
        run_dir / "cost_vs_quality.png",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--strongest", required=True)
    parser.add_argument("--embedder", default="tfidf")
    parser.add_argument("--mentor", action="store_true", help="truncation, two costs, lambda sweep")
    parser.add_argument(
        "--mentor2", action="store_true", help="one-source API price, joint policy, price ratio, test cost"
    )
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    if args.mentor2:
        mentor2_report(run_dir, args.strongest, args.embedder)
        return
    if args.mentor:
        mentor_report(run_dir, args.strongest, args.embedder)
        return
    cascade = cascade_table(run_dir, args.strongest)
    cascade.to_csv(run_dir / "cascade.csv", index=False)
    print(cascade.round(4).to_string(index=False))
    lengths = length_table(run_dir, args.embedder)
    lengths.to_csv(run_dir / "length_prediction.csv", index=False)
    print(lengths.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
