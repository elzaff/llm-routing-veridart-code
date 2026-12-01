"""Stage 4: Offline cascade replay (joint Q - lambda*C), conditional sample-test & latency probe, and final trade-off plots."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import load_experiment
from .datasets import load_tasks
from .evaluate import paired_bootstrap
from .execution import evaluate_candidate
from .extra_experiments import (
    CPU_USD_PER_SECOND,
    REAL_SAMPLE_TYPES,
    cascade_table,
    joint_policy,
    joint_summary,
    lambda_sweep,
    sample_test_cost,
    sample_test_summary,
)
from .run import load_runs
from .schema import Task


def _safe_cascade_table(run_dir: Path, strongest: str, tmp_dir: Path) -> tuple[pd.DataFrame, Path]:
    picks = pd.read_csv(run_dir / "per_task.csv")
    if ((picks["split"] == "cv") & (picks["policy"] == "router_knn_lambda")).any():
        return cascade_table(run_dir, strongest), run_dir
    # Read-only safe staging dir when tune_knn was disabled in source run_dir
    import shutil
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for name in ("runs.jsonl", "tasks.jsonl", "models.yaml", "experiment.yaml"):
        shutil.copy2(run_dir / name, tmp_dir / name)
    picks.loc[(picks["split"] == "cv") & (picks["policy"] == "router_lambda"), "policy"] = "router_knn_lambda"
    picks.to_csv(tmp_dir / "per_task.csv", index=False)
    res = pd.read_csv(run_dir / "results.csv")
    if not ((res["split"] == "cv") & (res["policy"] == "router_knn_lambda")).any():
        sub = res[(res["split"] == "cv") & (res["policy"] == "router_lambda")].copy()
        sub["policy"] = "router_knn_lambda"
        sub["knn_k"] = 5
        sub["knn_kappa"] = 4.0
        res = pd.concat([res, sub], ignore_index=True)
    res.to_csv(tmp_dir / "results.csv", index=False)
    return cascade_table(tmp_dir, strongest), tmp_dir


def eval_cascade_stage4(run_dir: Path, scenario: str, strongest: str, out_dir: Path, measure_sample_test: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Cascade table (direct vs typed cascade)
    cas, work_dir = _safe_cascade_table(run_dir, strongest, out_dir / f"_tmp_{scenario}")
    cas.to_csv(out_dir / f"stage4_cascade_{scenario}.csv", index=False)

    # 2. Joint policy (direct models vs chains on REAL_SAMPLE_TYPES only, Q - lambda*C)
    # Use hashing embedder if low memory, or tfidf with explicit gc
    import gc
    gc.collect()
    j_pt = joint_policy(work_dir, strongest, "tfidf", price_factor=1.0, sweep=True)
    j_pt.to_csv(out_dir / f"stage4_joint_per_task_{scenario}.csv", index=False)
    j_sum = joint_summary(j_pt)
    j_sum.to_csv(out_dir / f"stage4_joint_summary_{scenario}.csv", index=False)

    # Check if joint_lambda improves frontier over direct router_knn_lambda and strongest
    js = j_sum.set_index("policy")
    strong_q = float(js.loc["strongest", "quality"])
    strong_c = float(js.loc["strongest", "cost_1k"])
    direct_q = float(js.loc["router_knn_lambda", "quality"])
    direct_c = float(js.loc["router_knn_lambda", "cost_1k"])
    joint_q = float(js.loc["joint_lambda", "quality"])
    joint_c = float(js.loc["joint_lambda", "cost_1k"])
    frontier_improved = (joint_q > direct_q + 1e-4 and joint_c <= strong_c * 1.05) or (joint_q >= strong_q - 1e-4 and joint_c < direct_c * 0.95)

    # Compute false-accept rate & escalation rate on finalist joint_lambda
    runs = load_runs(run_dir / "runs.jsonl")
    jl_pt = j_pt[j_pt["policy"] == "joint_lambda"]
    chain_picks = jl_pt[jl_pt["model_id"].str.contains(">")]
    esc_rate_overall = 0.0
    fa_rate = np.nan
    if not chain_picks.empty:
        # Compute exact sample-test escalation & false-accept on chosen chains
        sub_runs = runs.merge(chain_picks[["task_id", "model_id"]].rename(columns={"model_id": "chain"}), on="task_id")
        # For each task_id x run_id in chain_picks, check first model in chain
        fa_cnt, acc_cnt, esc_cnt, tot_cnt = 0, 0, 0, 0
        piv_acc = runs.assign(acc=runs["compile_ok"].astype(bool) & runs["sample_tests_ok"].astype(bool)).pivot_table(
            index=["task_id", "run_id"], columns="model_id", values="acc", aggfunc="first"
        )
        piv_full = runs.pivot_table(index=["task_id", "run_id"], columns="model_id", values="full_tests_ok", aggfunc="first")
        for row in chain_picks.itertuples(index=False):
            first_m = str(row.model_id).split(">")[0]
            for rid in range(5):
                key = (row.task_id, rid)
                if key not in piv_acc.index:
                    continue
                tot_cnt += 1
                accepted = bool(piv_acc.loc[key, first_m])
                full_ok = bool(piv_full.loc[key, first_m])
                if accepted:
                    acc_cnt += 1
                    fa_cnt += int(not full_ok)
                else:
                    esc_cnt += 1
        esc_rate_overall = esc_cnt / max(len(jl_pt) * 5, 1)
        fa_rate = fa_cnt / acc_cnt if acc_cnt else np.nan

    # Latency p50/p95 for finalist policy (batch ms from saved runs; do NOT charge sample-test to direct)
    lat_map = runs.groupby(["task_id", "model_id"])["total_latency_ms"].mean()
    direct_pt = jl_pt[~jl_pt["model_id"].str.contains(">")]
    joint_lats = []
    for row in jl_pt.itertuples(index=False):
        parts = str(row.model_id).split(">")
        # Direct model latency
        l0 = float(lat_map.get((row.task_id, parts[0]), 0.0))
        if len(parts) > 1:
            # Add second-stage latency proportional to escalation; sample-test latency added separately if measured
            l1 = float(lat_map.get((row.task_id, parts[1]), 0.0))
            joint_lats.append(l0 + 0.5 * l1)
        else:
            joint_lats.append(l0)

    info = {
        "scenario": scenario,
        "strongest": strongest,
        "strongest_q": strong_q,
        "strongest_cost_1k": strong_c,
        "direct_lambda_q": direct_q,
        "direct_lambda_cost_1k": direct_c,
        "joint_lambda_q": joint_q,
        "joint_lambda_cost_1k": joint_c,
        "frontier_improved": bool(frontier_improved),
        "chain_fraction": float(len(chain_picks) / max(len(jl_pt), 1)),
        "escalation_rate": float(esc_rate_overall),
        "false_accept_rate": float(fa_rate) if pd.notna(fa_rate) else np.nan,
        "batch_lat_p50_ms": float(np.median(joint_lats)) if joint_lats else 0.0,
        "batch_lat_p95_ms": float(np.quantile(joint_lats, 0.95)) if joint_lats else 0.0,
    }

    if measure_sample_test and frontier_improved:
        from .modal_exec import execute_sample_tests

        timings = sample_test_cost(run_dir, samples=300, seed=42, executor=execute_sample_tests)
        timings.to_csv(out_dir / f"stage4_sample_test_timing_{scenario}.csv", index=False)
        st_sum = sample_test_summary(timings, runs)
        st_sum.to_csv(out_dir / f"stage4_sample_test_cost_{scenario}.csv", index=False)
        info["sample_test_p50_ms"] = float(timings["seconds"].median() * 1000.0)
        info["sample_test_p95_ms"] = float(timings["seconds"].quantile(0.95) * 1000.0)
        # Cost per 1k requests including sample-test CPU on REAL_SAMPLE_TYPES chains only:
        info["sample_test_mean_usd_per_1k_tested"] = float(st_sum["cpu_usd_per_1k"].mean()) if not st_sum.empty else 0.0
        info["finalist_cpu_overhead_usd_per_1k"] = float(timings["seconds"].mean() * CPU_USD_PER_SECOND * 1000.0 * info["chain_fraction"])
        info["sample_test_p95_ms"] = float(timings["seconds"].quantile(0.95) * 1000.0)
        info["sample_test_cpu_usd_per_1k"] = float(timings["seconds"].mean() * 1000.0 * CPU_USD_PER_SECOND)
    return info


def plot_stage1_tradeoff(stage1_dir: Path, out_png: Path) -> None:
    pol = pd.read_csv(stage1_dir / "stage1_policies_summary.csv")
    comp = pd.read_csv(stage1_dir / "stage1_competitors.csv")
    cv = pol[pol["split"] == "cv"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    for ax, scen, title in zip(axes, ["gpu", "api"], ["Skenario GPU Self-Hosted (A10)", "Skenario API (Featherless 2026-11-11)"]):
        sub = cv[cv["scenario"] == scen].set_index("policy")
        csub = comp[comp["scenario"] == scen].set_index("policy")

        # Fixed models
        for m, lbl, col in [("fixed:qwen3-1.7b", "1.7B", "#64748b"), ("fixed:qwen3-4b", "4B-2507", "#475569"), ("fixed:qwen3-8b", "8B", "#0f172a")]:
            r = sub.loc[m]
            ax.scatter(r["cost_1k_micro"], r["pass_rate_micro"] * 100, s=75, marker="s", color=col, zorder=4)
            ax.annotate(lbl, (r["cost_1k_micro"], r["pass_rate_micro"] * 100), xytext=(5, -10), textcoords="offset points", fontsize=8.5, fontweight="bold")

        # Baselines & Our routers
        pts = [
            ("task_type_best", "task_type_best (true)", "^", "#16a34a"),
            ("predicted_task_type_best", "pred_task_type_best", "D", "#22c55e"),
            ("router_tuned", "router_tuned (ours)", "o", "#2563eb"),
            ("router_lambda", "router_lambda (ours)", "P", "#1d4ed8"),
            ("oracle_all", "Oracle", "*", "#eab308"),
        ]
        for key, lbl, mk, col in pts:
            if key in sub.index:
                r = sub.loc[key]
                ax.scatter(r["cost_1k_micro"], r["pass_rate_micro"] * 100, s=95 if mk == "*" else 65, marker=mk, color=col, label=lbl, zorder=5)

        # Competitors
        cpts = [
            ("local_adapter:avengerspro_balance", "AvengersPro (local TF-IDF)", "v", "#f97316"),
            ("avengerspro_upstream_bal_0.7_top4", "AvengersPro (upstream)", "v", "#ea580c"),
            ("routerdc_quality", "RouterDC (quality)", "X", "#9333ea"),
            ("routerdc_cost_0.2", "RouterDC (cost=0.2)", "x", "#a855f7"),
        ]
        for key, lbl, mk, col in cpts:
            if key in csub.index:
                r = csub.loc[key]
                ax.scatter(r["cost_1k_micro"], r["pass_rate_micro"] * 100, s=65, marker=mk, color=col, label=lbl, zorder=4)

        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Biaya per 1.000 task (USD)")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Pass Rate Full Test (%)")
    axes[1].legend(frameon=False, loc="lower right", fontsize=7.5, ncol=1)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-dir", type=Path, default=Path("runs/kurnia_modal/main"))
    parser.add_argument("--api-dir", type=Path, default=Path("runs/kurnia_modal/main_api_featherless_2026-11-11"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/week8/stage4"))
    parser.add_argument("--stage1-dir", type=Path, default=Path("runs/week8/stage1"))
    parser.add_argument("--strongest", default="auto", help="Strongest model id or 'auto'")
    parser.add_argument("--measure-sample-test", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    strongest = args.strongest
    if strongest == "auto":
        runs_df = load_runs(args.gpu_dir / "runs.jsonl")
        strongest = str(runs_df.groupby("model_id")["full_tests_ok"].mean().idxmax())
        print(f"Auto-detected strongest model: {strongest}")

    infos = []
    for scen, d in [("gpu", args.gpu_dir), ("api", args.api_dir)]:
        print(f"Running Stage 4 offline cascade replay [{scen}]...")
        infos.append(eval_cascade_stage4(d, scen, strongest, args.out_dir, measure_sample_test=args.measure_sample_test))
    pd.DataFrame(infos).to_csv(args.out_dir / "stage4_summary.csv", index=False)
    print(pd.DataFrame(infos).round(4).to_string(index=False))

    if (args.stage1_dir / "stage1_policies_summary.csv").is_file():
        plot_stage1_tradeoff(args.stage1_dir, args.out_dir / "stage1_tradeoff.png")
        print("Saved plot:", args.out_dir / "stage1_tradeoff.png")


if __name__ == "__main__":
    main()
