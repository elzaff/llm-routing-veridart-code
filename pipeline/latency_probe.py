"""Measure warm, single-request Modal latency on a balanced 100-task slice."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import modal_batch
from .config import load_experiment
from .pilot import sample_tasks
from .prompts import render_prompt
from .datasets import load_tasks


def run(run_dir: Path, keys: list[str]) -> tuple[Path, Path]:
    import modal

    tasks = sample_tasks(load_tasks(run_dir / "tasks.jsonl"), per_type=21, seed=42)
    prompts = [render_prompt(task) for task in tasks]
    config = load_experiment(run_dir / "experiment.yaml")
    function = modal.Function.from_name(modal_batch.APP_NAME, "generate_latency_probe")
    output = run_dir / "latency_probe"
    output.mkdir(parents=True, exist_ok=True)
    summary, samples = [], []
    for key in keys:
        result = function.remote(key, prompts, 1, config.max_tokens, config.seed)
        times = [row["latency_ms"] for row in result["latency_samples"]]
        assert len(times) == 100, f"expected 100 timed requests for {key}, got {len(times)}"
        summary.append(
            {
                "model_id": key,
                "repo": result["repo"],
                "revision": result["revision"],
                "gpu": result["gpu"],
                "concurrency": result["concurrency"],
                "warmup_requests": result["warmup_requests"],
                "timed_requests": len(times),
                "load_seconds": result["load_seconds"],
                "p50_ms": float(np.percentile(times, 50)),
                "p95_ms": float(np.percentile(times, 95)),
            }
        )
        samples.extend({"model_id": key, "request_index": index, **row}
                       for index, row in enumerate(result["latency_samples"]))
        (output / f"{key}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary_path, samples_path = output / "summary.csv", output / "samples.csv"
    pd.DataFrame(summary).to_csv(summary_path, index=False)
    pd.DataFrame(samples).to_csv(samples_path, index=False)
    print(pd.DataFrame(summary).round(2).to_string(index=False))
    return summary_path, samples_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--models", default="qwen3-1.7b,qwen3-4b,qwen3-8b")
    args = parser.parse_args()
    run(args.run_dir, args.models.split(","))


if __name__ == "__main__":
    main()
