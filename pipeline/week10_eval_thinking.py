"""Week 10: Unified Leaderboard, Proportional Market API Sensitivity, and Final Charts."""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .config import load_experiment, load_models
from .datasets import load_tasks
from .evaluate import aggregate_runs, assign_folds, build_policies, task_groups
from .extra_experiments import api_cost_view
from .router import compute_rci
from .run import load_runs
from .week8_stage1 import cluster_paired_bootstrap
from .week9_pre_routers import evaluate_week9_pre_routers
from .week9_veridart import evaluate_veridart


# Balanced monotonic market API pricing (USD per 1M tokens: input, output).
# Primary API pricing (`api_scale_1x_3x_10x`) scales strictly with model size (1.7B < 4B < 8B);
# `api_scale_1x_5x_20x` tests steeper frontier-style price dispersion.
PROPORTIONAL_API_SCENARIOS: dict[str, dict[str, tuple[float, float]]] = {
    "api_scale_1x_3x_10x": {
        "qwen3-1.7b": (0.05, 0.15),
        "qwen3-1.7b-think": (0.05, 0.15),
        "qwen3-4b": (0.15, 0.45),
        "qwen3-4b-original": (0.15, 0.45),
        "qwen3-4b-original-think": (0.15, 0.45),
        "qwen3-8b": (0.50, 1.50),
        "qwen3-8b-think": (0.50, 1.50),
        "qwen3.8-27b": (1.50, 4.50),
        "phi-4-mini": (0.12, 0.36),
    },
    "api_scale_1x_5x_20x": {
        "qwen3-1.7b": (0.04, 0.12),
        "qwen3-1.7b-think": (0.04, 0.12),
        "qwen3-4b": (0.20, 0.60),
        "qwen3-4b-original": (0.20, 0.60),
        "qwen3-4b-original-think": (0.20, 0.60),
        "qwen3-8b": (0.80, 2.40),
        "qwen3-8b-think": (0.80, 2.40),
        "qwen3.8-27b": (2.40, 7.20),
        "phi-4-mini": (0.15, 0.45),
    },
}


def build_proportional_api_view(
    gpu_dir: Path,
    out_dir: Path,
    price_table: dict[str, tuple[float, float]],
    label: str,
) -> Path:
    """Create a repriced run directory under proportional market API pricing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("tasks.jsonl", "experiment.yaml"):
        if (gpu_dir / fname).is_file():
            shutil.copy2(gpu_dir / fname, out_dir / fname)

    models_cfg = yaml.safe_load((gpu_dir / "models.yaml").read_text(encoding="utf-8"))
    for m in models_cfg.get("models", []):
        mid = m["model_id"]
        pin, pout = price_table.get(mid, (0.20, 0.60))
        m["hosting"] = "api"
        m["price_input_per_mtok"] = pin
        m["price_output_per_mtok"] = pout
        m["gpu_cost_per_second"] = 0.0
    (out_dir / "models.yaml").write_text(yaml.safe_dump(models_cfg, sort_keys=False), encoding="utf-8")

    # Recompute cost_usd in runs.jsonl without touching raw files
    with (gpu_dir / "runs.jsonl").open("r", encoding="utf-8") as fin, (out_dir / "runs.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            mid = row["model_id"]
            pin, pout = price_table.get(mid, (0.20, 0.60))
            ptok = float(row.get("prompt_tokens", 0) or 0)
            otok = float(row.get("output_tokens", 0) or 0)
            row["cost_usd"] = (ptok * pin + otok * pout) / 1_000_000.0
            row["cost_source"] = label
            row["hosting"] = "api"
            # Preserve raw_output_path resolvable from out_dir or absolute
            raw_p = Path(str(row.get("raw_output_path", "")).replace("\\", "/"))
            if not raw_p.is_absolute():
                cand = gpu_dir / raw_p
                if cand.is_file():
                    row["raw_output_path"] = str(cand)
            fout.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return out_dir


def _fixed_and_prior_baselines(run_dir: Path, scenario: str) -> list[dict]:
    config = load_experiment(run_dir / "experiment.yaml")
    models = load_models(run_dir / "models.yaml")
    model_ids = [m.model_id for m in models]
    tasks_list = load_tasks(run_dir / "tasks.jsonl")
    runs = load_runs(run_dir / "runs.jsonl")
    agg = aggregate_runs(runs, tasks_list)
    q_piv = agg.pivot_table(index="task_id", columns="model_id", values="pass_rate", aggfunc="mean")
    c_piv = agg.pivot_table(index="task_id", columns="model_id", values="mean_cost", aggfunc="mean")
    strongest = str(runs.groupby("model_id")["full_tests_ok"].mean().idxmax())

    tasks_df = pd.DataFrame([t.to_dict() for t in tasks_list])
    tasks_df["group"] = task_groups(tasks_df)
    folded = assign_folds(tasks_df, n_splits=config.folds, seed=config.seed)
    tids = folded["task_id"].astype(str).tolist()
    groups = folded["group"].astype(str).to_numpy()
    ref_q = q_piv.loc[tids, strongest].to_numpy(dtype=float)
    ref_c = c_piv.loc[tids, strongest].to_numpy(dtype=float)
    ref_cost_1k = float(ref_c.mean() * 1000.0)
    or_q = q_piv.loc[tids, model_ids].max(axis=1).to_numpy(dtype=float)
    oracle_gap = float(or_q.mean() - ref_q.mean())

    q_mat = q_piv.loc[tids, model_ids].to_numpy(dtype=float)
    c_mat = c_piv.loc[tids, model_ids].to_numpy(dtype=float)
    m2idx = {m: i for i, m in enumerate(model_ids)}

    rows = []
    # Fixed models
    for mid in model_ids:
        mq = q_piv.loc[tids, mid].to_numpy(dtype=float)
        mc = c_piv.loc[tids, mid].to_numpy(dtype=float)
        dq, dq_lo, dq_hi = cluster_paired_bootstrap(mq, ref_q, groups)
        cost_1k = float(mc.mean() * 1000.0)
        saving = 1.0 - (cost_1k / ref_cost_1k) if ref_cost_1k > 0 else 0.0
        rci = compute_rci(q_mat, c_mat, [m2idx[mid]] * len(tids))
        rows.append({
            "scenario": scenario,
            "family": "fixed",
            "method": f"fixed:{mid}",
            "tasks": len(tids),
            "pass_rate": float(mq.mean()),
            "cost_1k": cost_1k,
            "saving_vs_strongest": saving,
            "dq_vs_strongest": dq,
            "dq_ci_low": dq_lo,
            "dq_ci_high": dq_hi,
            "gate_pass": bool(saving >= 0.10 and dq_lo >= -0.01),
            "oracle_gap_closure_pct": float((mq.mean() - ref_q.mean()) / oracle_gap * 100.0) if oracle_gap > 1e-6 else 0.0,
            **rci,
        })

    # Task-type best (true-label upper baseline per fold)
    tt_picks = []
    for fold in sorted(folded["fold"].unique()):
        tr_ids = set(folded[folded["fold"] != fold]["task_id"].astype(str))
        te_df = folded[folded["fold"] == fold]
        pol = build_policies(agg[agg["task_id"].isin(tr_ids)])
        for r in te_df.itertuples(index=False):
            m = pol.task_type_best.get(str(r.task_type), pol.best_single)
            tt_picks.append((str(r.task_id), str(r.group), m))
    tt_df = pd.DataFrame(tt_picks, columns=["task_id", "group", "model_id"])
    tt_q = np.array([q_piv.loc[r.task_id, r.model_id] for r in tt_df.itertuples(index=False)], dtype=float)
    tt_c = np.array([c_piv.loc[r.task_id, r.model_id] for r in tt_df.itertuples(index=False)], dtype=float)
    tt_ref_q = q_piv.loc[tt_df["task_id"].tolist(), strongest].to_numpy(dtype=float)
    dq, dq_lo, dq_hi = cluster_paired_bootstrap(tt_q, tt_ref_q, tt_df["group"].to_numpy(dtype=str))
    cost_1k = float(tt_c.mean() * 1000.0)
    saving = 1.0 - (cost_1k / ref_cost_1k) if ref_cost_1k > 0 else 0.0
    rci_tt = compute_rci(
        q_piv.loc[tt_df["task_id"].tolist(), model_ids].to_numpy(dtype=float),
        c_piv.loc[tt_df["task_id"].tolist(), model_ids].to_numpy(dtype=float),
        [m2idx[m] for m in tt_df["model_id"]],
    )
    rows.append({
        "scenario": scenario,
        "family": "baseline",
        "method": "task_type_best",
        "tasks": len(tt_df),
        "pass_rate": float(tt_q.mean()),
        "cost_1k": cost_1k,
        "saving_vs_strongest": saving,
        "dq_vs_strongest": dq,
        "dq_ci_low": dq_lo,
        "dq_ci_high": dq_hi,
        "gate_pass": bool(saving >= 0.10 and dq_lo >= -0.01),
        "oracle_gap_closure_pct": float((tt_q.mean() - tt_ref_q.mean()) / oracle_gap * 100.0) if oracle_gap > 1e-6 else 0.0,
        **rci_tt,
    })

    # Oracle
    tied_best_cost = []
    for tid in tids:
        q_row = q_piv.loc[tid, model_ids].to_numpy(dtype=float)
        c_row = c_piv.loc[tid, model_ids].to_numpy(dtype=float)
        best_q = np.nanmax(q_row)
        idx_best = np.where(np.isclose(q_row, best_q))[0]
        tied_best_cost.append(float(np.nanmin(c_row[idx_best])))
    or_c = np.array(tied_best_cost, dtype=float)
    dq, dq_lo, dq_hi = cluster_paired_bootstrap(or_q, ref_q, groups)
    or_cost_1k = float(or_c.mean() * 1000.0)
    rows.append({
        "scenario": scenario,
        "family": "oracle",
        "method": "oracle_all",
        "tasks": len(tids),
        "pass_rate": float(or_q.mean()),
        "cost_1k": or_cost_1k,
        "saving_vs_strongest": 1.0 - (or_cost_1k / ref_cost_1k) if ref_cost_1k > 0 else 0.0,
        "dq_vs_strongest": dq,
        "dq_ci_low": dq_lo,
        "dq_ci_high": dq_hi,
        "gate_pass": True,
        "oracle_gap_closure_pct": 100.0,
        "rci_dominated_fraction": 0.0,
        "rci_quality_regret": 0.0,
        "rci_cost_premium": 0.0,
    })
    return rows


def generate_charts(board: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_df = board[board["scenario"] == "gpu"].copy()
    if not gpu_df.empty:
        # 1. Pareto frontier
        fig, ax = plt.subplots(figsize=(8.2, 5.2))
        colors = {"fixed": "#475569", "baseline": "#16a34a", "pre_router": "#2563eb", "veridart": "#dc2626", "veridart_ablation": "#9333ea", "oracle": "#eab308"}
        markers = {"fixed": "s", "baseline": "^", "pre_router": "o", "veridart": "*", "veridart_ablation": "D", "oracle": "*"}
        for fam, grp in gpu_df.groupby("family"):
            ax.scatter(
                grp["cost_1k"], grp["pass_rate"] * 100.0,
                s=130 if fam in {"veridart", "oracle"} else 65,
                c=colors.get(fam, "#334155"),
                marker=markers.get(fam, "o"),
                label=fam,
                zorder=5 if fam == "veridart" else 3,
            )
        for r in gpu_df.itertuples(index=False):
            if r.family in {"fixed", "oracle", "baseline"} or "g0.05" in r.method or "g0" == r.method.split("_")[-1]:
                ax.annotate(r.method, (r.cost_1k, r.pass_rate * 100.0), xytext=(4, 4), textcoords="offset points", fontsize=7.2)
        ax.set_xlabel("GPU Cost per 1,000 Tasks (USD)")
        ax.set_ylabel("Full-Test Pass Rate (%)")
        ax.set_title("Week 10 Pareto Frontier (GPU Self-Hosted)")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        fig.savefig(out_dir / "pareto_frontier.png", dpi=180)
        plt.close(fig)

        # 2. Oracle gap closure waterfall
        picks = []
        for lbl, mask in [
            ("Strongest Fixed", gpu_df["saving_vs_strongest"].abs() < 1e-6),
            ("Task-Type Best", gpu_df["method"] == "task_type_best"),
            ("Best Pre-Router", gpu_df["family"] == "pre_router"),
            ("VeriDART-Code (Pure)", gpu_df["family"] == "veridart"),
            ("Oracle", gpu_df["family"] == "oracle"),
        ]:
            sub = gpu_df[mask]
            if not sub.empty:
                best = sub.sort_values("pass_rate", ascending=False).iloc[0]
                picks.append((lbl, best["pass_rate"] * 100.0))
        if picks:
            fig, ax = plt.subplots(figsize=(7.5, 4.6))
            xs = np.arange(len(picks))
            vals = [v for _, v in picks]
            cols = ["#64748b", "#16a34a", "#2563eb", "#dc2626", "#eab308"][: len(picks)]
            ax.bar(xs, vals, color=cols, width=0.58)
            for i, v in enumerate(vals):
                ax.text(i, v + 0.6, f"{v:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
            ax.set_xticks(xs, [k for k, _ in picks], rotation=12)
            ax.set_ylabel("Pass Rate (%)")
            ax.set_title("Oracle Gap Closure Across Routing Generations")
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(out_dir / "oracle_gap_waterfall.png", dpi=180)
            plt.close(fig)

    # 3. API sensitivity chart (cost savings across pricing scenarios)
    api_rows = board[board["scenario"].str.startswith("api") & board["family"].isin(["veridart", "pre_router"])].copy()
    if not api_rows.empty:
        best_api = api_rows.sort_values("pass_rate", ascending=False).groupby(["scenario", "family"], as_index=False).first()
        fig, ax = plt.subplots(figsize=(7.8, 4.6))
        scens = sorted(best_api["scenario"].unique())
        x = np.arange(len(scens))
        w = 0.34
        for idx, fam in enumerate(["pre_router", "veridart"]):
            vals = []
            for sc in scens:
                sub = best_api[(best_api["scenario"] == sc) & (best_api["family"] == fam)]
                vals.append(float(sub["saving_vs_strongest"].iloc[0] * 100.0) if not sub.empty else 0.0)
            ax.bar(x + (idx - 0.5) * w, vals, width=w, label=fam, color="#2563eb" if fam == "pre_router" else "#dc2626")
        ax.axhline(0.0, color="#0f172a", linewidth=0.8)
        ax.set_xticks(x, scens)
        ax.set_ylabel("Cost Saving vs Strongest (%)")
        ax.set_title("API Pricing Sensitivity (Featherless Literal vs Proportional Scaling)")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_dir / "api_sensitivity.png", dpi=180)
        plt.close(fig)


def run_week10_eval(
    gpu_dir: Path,
    out_dir: Path,
    api_dir: Path | None = None,
    use_minilm: bool = False,
    run_dryrun: bool = False,
    run_cruxi_ablation: bool = False,
    include_proportional_api: bool = True,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios: list[tuple[str, Path]] = [("gpu", gpu_dir)]

    if api_dir is not None and api_dir.is_dir():
        scenarios.append(("api_featherless", api_dir))
    else:
        auto_api = out_dir / "_api_featherless"
        try:
            api_cost_view(gpu_dir, auto_api)
            scenarios.append(("api_featherless", auto_api))
        except KeyError:
            pass

    if include_proportional_api:
        for sc_name, pmap in PROPORTIONAL_API_SCENARIOS.items():
            sc_dir = out_dir / f"_{sc_name}"
            build_proportional_api_view(gpu_dir, sc_dir, pmap, sc_name)
            scenarios.append((sc_name, sc_dir))

    rows = []
    pre_split_cache: dict = {}
    vd_type_cache: dict = {}
    vd_draft_cache: dict = {}
    for scen, d in scenarios:
        rows.extend(_fixed_and_prior_baselines(d, scen))
        pre_sum, _ = evaluate_week9_pre_routers(
            d, scen, out_dir / "pre" / scen, use_minilm=use_minilm, split_cache=pre_split_cache
        )
        pre_sum.to_csv(out_dir / "pre" / scen / f"week9_pre_summary_{scen}.csv", index=False)
        for r in pre_sum[pre_sum["split"] == "cv"].itertuples(index=False):
            saving = float(r.saving_vs_strongest)
            rows.append({
                "scenario": scen,
                "family": "pre_router",
                "method": r.method,
                "tasks": int(r.tasks),
                "pass_rate": float(r.pass_rate),
                "cost_1k": float(r.cost_1k),
                "saving_vs_strongest": saving,
                "dq_vs_strongest": float(r.dq_vs_strongest),
                "dq_ci_low": float(r.dq_ci_low),
                "dq_ci_high": float(r.dq_ci_high),
                "gate_pass": bool(saving >= 0.10 and r.dq_ci_low >= -0.01),
                "oracle_gap_closure_pct": np.nan,
                "rci_dominated_fraction": float(r.rci_dominated_fraction),
                "rci_quality_regret": float(r.rci_quality_regret),
                "rci_cost_premium": float(r.rci_cost_premium),
            })

        vd_sum = evaluate_veridart(
            d, scen, out_dir / "veridart" / scen,
            run_dryrun=run_dryrun, run_cruxi_ablation=run_cruxi_ablation,
            cache_dir=out_dir / "veridart_cache",
            type_cache=vd_type_cache,
            draft_cache=vd_draft_cache,
        )
        vd_sum.to_csv(out_dir / "veridart" / scen / f"week9_veridart_summary_{scen}.csv", index=False)
        for r in vd_sum[vd_sum["split"] == "cv"].itertuples(index=False):
            saving = float(r.saving_vs_strongest)
            fam = "veridart_ablation" if "cruxi_inv" in r.policy else "veridart"
            rows.append({
                "scenario": scen,
                "family": fam,
                "method": r.policy,
                "tasks": int(r.tasks),
                "pass_rate": float(r.pass_rate),
                "cost_1k": float(r.cost_1k),
                "saving_vs_strongest": saving,
                "dq_vs_strongest": float(r.dq_vs_strongest),
                "dq_ci_low": float(r.dq_ci_low),
                "dq_ci_high": float(r.dq_ci_high),
                "gate_pass": bool(saving >= 0.10 and r.dq_ci_low >= -0.01),
                "oracle_gap_closure_pct": float(r.oracle_gap_closure_pct),
                "escalation_rate": float(r.escalation_rate),
                "false_accept_rate": float(r.false_accept_rate) if pd.notna(r.false_accept_rate) else np.nan,
                "dart2_fraction": float(r.dart2_fraction),
                "cas1_fraction": float(r.cas1_fraction),
                "rci_dominated_fraction": np.nan,
                "rci_quality_regret": np.nan,
                "rci_cost_premium": np.nan,
            })

    board = pd.DataFrame(rows).sort_values(["scenario", "pass_rate"], ascending=[True, False]).reset_index(drop=True)
    board.to_csv(out_dir / "week10_leaderboard.csv", index=False)
    generate_charts(board, out_dir / "charts")
    return board


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-dir", type=Path, default=Path("runs/week9/pilot_200x3x7"))
    parser.add_argument("--api-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/week10/eval_thinking"))
    parser.add_argument("--use-minilm", action="store_true")
    parser.add_argument("--run-dryrun", action="store_true")
    parser.add_argument("--run-cruxi-ablation", action="store_true")
    parser.add_argument("--no-prop-api", action="store_true")
    args = parser.parse_args()

    board = run_week10_eval(
        args.gpu_dir,
        args.out_dir,
        api_dir=args.api_dir,
        use_minilm=args.use_minilm,
        run_dryrun=args.run_dryrun,
        run_cruxi_ablation=args.run_cruxi_ablation,
        include_proportional_api=not args.no_prop_api,
    )
    print(board[board["scenario"] == "gpu"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
