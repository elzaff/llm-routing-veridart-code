"""Stage 2 helpers: merge parallel sharded Modal pilot runs, compute truncation/timing/cost, and evaluate 7-option pool."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import load_experiment, load_models
from .datasets import load_tasks, save_tasks
from .evaluate import aggregate_runs, assign_folds, paired_bootstrap
from .extra_experiments import api_cost_view, api_price
from .run import evaluate_saved_runs, load_runs


def merge_shards(base_dir: Path, shard_dirs: list[Path]) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = base_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    all_records = []
    timing = {}
    models_by_id = {}
    exp_yaml = None

    for sdir in shard_dirs:
        if not (sdir / "runs.jsonl").is_file():
            raise FileNotFoundError(f"missing runs.jsonl in {sdir}")
        for line in (sdir / "runs.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            # Copy raw file to unified raw/
            old_raw = Path(row["raw_output_path"])
            if old_raw.is_file():
                rel = Path(row["task_id"].replace("/", "_")) / row["model_id"] / f"run_{row['run_id']}.txt"
                # Preserve exact safe path under base_dir/raw
                parts = old_raw.parts
                if "raw" in parts:
                    rel = Path(*parts[parts.index("raw") + 1 :])
                new_raw = raw_dir / rel
                new_raw.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(old_raw, new_raw)
                row["raw_output_path"] = str(new_raw)
            all_records.append(row)

        if (sdir / "modal_timing.json").is_file():
            t = json.loads((sdir / "modal_timing.json").read_text(encoding="utf-8"))
            for k, v in t.items():
                if k not in timing:
                    timing[k] = dict(v)
                else:
                    timing[k]["generate_seconds"] = timing[k].get("generate_seconds", 0.0) + v.get("generate_seconds", 0.0)
                    timing[k]["load_seconds"] = timing[k].get("load_seconds", 0.0) + v.get("load_seconds", 0.0)
        if (sdir / "models.yaml").is_file():
            m = yaml.safe_load((sdir / "models.yaml").read_text(encoding="utf-8"))
            for item in m.get("models", []):
                models_by_id[item["model_id"]] = item
        if exp_yaml is None and (sdir / "experiment.yaml").is_file():
            exp_yaml = (sdir / "experiment.yaml").read_text(encoding="utf-8")

    # Deduplicate by (task_id, model_id, run_id) just in case
    dedup = {}
    for row in all_records:
        dedup[(row["task_id"], row["model_id"], int(row["run_id"]))] = row
    ordered = [dedup[k] for k in sorted(dedup)]

    with (base_dir / "runs.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in ordered:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    (base_dir / "modal_timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    (base_dir / "models.yaml").write_text(
        yaml.safe_dump({"price_snapshot_date": "2026-11-10", "models": [models_by_id[k] for k in sorted(models_by_id)]}, sort_keys=False),
        encoding="utf-8",
    )
    if exp_yaml:
        (base_dir / "experiment.yaml").write_text(exp_yaml, encoding="utf-8")


def truncation_and_token_report(run_dir: Path) -> pd.DataFrame:
    runs = load_runs(run_dir / "runs.jsonl")
    if "finish_reason" not in runs.columns:
        runs["finish_reason"] = ""
    if "reasoning_tokens" not in runs.columns:
        runs["reasoning_tokens"] = 0
    runs["truncated"] = (
        runs["error"].fillna("").str.startswith("truncated")
        | (runs["finish_reason"].fillna("") == "length")
        | (runs["output_tokens"] >= runs["max_tokens"])
    )
    prices = runs["model_id"].map(api_price)
    # No double counting: reasoning_tokens is already included in output_tokens!
    runs["answer_tokens"] = (runs["output_tokens"] - runs["reasoning_tokens"]).clip(lower=0)
    runs["api_usd"] = (runs["prompt_tokens"] * prices.str[0] + runs["output_tokens"] * prices.str[1]) / 1_000_000

    rows = []
    for (mid, tt), grp in [
        *runs.groupby(["model_id", "task_type"]),
        *(( (m, "ALL"), g ) for m, g in runs.groupby("model_id")),
    ]:
        rows.append({
            "model_id": mid,
            "task_type": tt,
            "samples": int(len(grp)),
            "pass_rate": float(grp["full_tests_ok"].mean()),
            "trunc_pct": float(grp["truncated"].mean() * 100.0),
            "mean_prompt_tokens": float(grp["prompt_tokens"].mean()),
            "mean_output_tokens": float(grp["output_tokens"].mean()),
            "mean_reasoning_tokens": float(grp["reasoning_tokens"].mean()),
            "mean_answer_tokens": float(grp["answer_tokens"].mean()),
            "gpu_usd_per_1k": float(grp["cost_usd"].mean() * 1000.0),
            "api_usd_per_1k": float(grp["api_usd"].mean() * 1000.0),
            "mean_batch_ms": float(grp["total_latency_ms"].mean()),
        })
    return pd.DataFrame(rows).sort_values(["model_id", "task_type"]).reset_index(drop=True)


def evaluate_7opt_and_gate(gpu_dir: Path) -> pd.DataFrame:
    # Evaluate GPU
    evaluate_saved_runs(
        gpu_dir / "runs.jsonl", gpu_dir / "tasks.jsonl", gpu_dir / "models.yaml",
        gpu_dir / "experiment.yaml", gpu_dir, embedder_name="tfidf", light=True, tune_knn=True,
    )
    # Build API view & evaluate API
    api_dir = gpu_dir.with_name(gpu_dir.name + "_api_featherless_2026-11-11")
    api_cost_view(gpu_dir, api_dir)
    evaluate_saved_runs(
        api_dir / "runs.jsonl", api_dir / "tasks.jsonl", api_dir / "models.yaml",
        api_dir / "experiment.yaml", api_dir, embedder_name="tfidf", light=True, tune_knn=True,
    )
    rows = []
    for scen, d in [("gpu", gpu_dir), ("api", api_dir)]:
        pt = pd.read_csv(d / "per_task.csv")
        cv = pt[pt["split"] == "cv"]
        strong = cv[cv["policy"] == "strongest"].set_index("task_id")
        for pol, grp in cv.groupby("policy"):
            g = grp.set_index("task_id")
            r = strong.loc[g.index]
            dq, dq_lo, dq_hi = paired_bootstrap(g["pass_rate"], r["pass_rate"], samples=1000, seed=42)
            c_ratio = float(g["mean_cost"].mean() / r["mean_cost"].mean()) if r["mean_cost"].mean() > 0 else 1.0
            saving = 1.0 - c_ratio
            gate_pass = (saving >= 0.10) and (dq_lo >= -0.01)
            rows.append({
                "scenario": scen,
                "policy": pol,
                "tasks": int(len(g)),
                "pass_rate": float(g["pass_rate"].mean()),
                "cost_1k": float(g["mean_cost"].mean() * 1000.0),
                "cost_saving_vs_strongest": saving,
                "dq_vs_strongest": dq,
                "dq_ci_low": dq_lo,
                "dq_ci_high": dq_hi,
                "gate_pass": bool(gate_pass),
            })
    gate_df = pd.DataFrame(rows)
    gate_df.to_csv(gpu_dir / "gate_summary.csv", index=False)
    return gate_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base_dir", type=Path)
    parser.add_argument("--merge-glob", default="shards/*")
    parser.add_argument("--eval", action="store_true")
    args = parser.parse_args()

    shard_dirs = sorted(p for p in args.base_dir.glob(args.merge_glob) if p.is_dir())
    if shard_dirs:
        merge_shards(args.base_dir, shard_dirs)
        print(f"Merged {len(shard_dirs)} shards into {args.base_dir}")
    tbl = truncation_and_token_report(args.base_dir)
    tbl.to_csv(args.base_dir / "stage2_model_by_type.csv", index=False)
    print(tbl[tbl["task_type"] == "ALL"].round(4).to_string(index=False))
    if args.eval:
        gate = evaluate_7opt_and_gate(args.base_dir)
        print("\n--- GATE SUMMARY ---")
        print(gate.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
