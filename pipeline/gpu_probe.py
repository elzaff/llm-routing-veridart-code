"""Compare A10 and L40S on the exact same small, balanced prompt set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import modal_batch
from .datasets import load_tasks
from .prompts import render_prompt

CPU_USD_PER_CORE_SECOND = 0.0000131
MEMORY_USD_PER_GIB_SECOND = 0.00000222
WORKER_CPU_CORES = 4
WORKER_MEMORY_GIB = 16
MODELS = ("qwen3-4b", "qwen3-8b")


def run(run_dir: Path) -> Path:
    import modal

    tasks = load_tasks(run_dir / "tasks.jsonl")
    prompts = [render_prompt(task) for task in tasks]
    output = run_dir.parent / "gpu_probe"
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    for gpu, function_name in (("A10G", "generate_batch"), ("L40S", "generate_batch_l40s")):
        function = modal.Function.from_name(modal_batch.APP_NAME, function_name)
        for model in MODELS:
            result = function.remote(model, prompts, 1, 8192, 42)
            rate = modal_batch.GPU_USD_PER_SECOND[result["gpu"]]
            total_seconds = result["load_seconds"] + result["generate_seconds"]
            cpu_memory_rate = (
                WORKER_CPU_CORES * CPU_USD_PER_CORE_SECOND
                + WORKER_MEMORY_GIB * MEMORY_USD_PER_GIB_SECOND
            )
            row = {
                "gpu": result["gpu"],
                "model_id": model,
                "tasks": len(tasks),
                "revision": result["revision"],
                "load_seconds": result["load_seconds"],
                "generate_seconds": result["generate_seconds"],
                "total_seconds": total_seconds,
                "gpu_usd": total_seconds * rate,
                "cpu_memory_usd": total_seconds * cpu_memory_rate,
                "modal_compute_usd": total_seconds * (rate + cpu_memory_rate),
                "output_tokens": sum(
                    sample["output_tokens"]
                    for task_result in result["results"]
                    for sample in task_result["samples"]
                ),
            }
            summary.append(row)
            (output / f"{result['gpu']}_{model}.json").write_text(
                json.dumps(result, indent=2), encoding="utf-8"
            )
    frame = pd.DataFrame(summary)
    assert len(frame) == len(MODELS) * 2 and frame["total_seconds"].gt(0).all()
    pivot = frame.pivot(index="model_id", columns="gpu", values="total_seconds")
    revisions = frame.pivot(index="model_id", columns="gpu", values="revision")
    costs = frame.pivot(index="model_id", columns="gpu", values="modal_compute_usd")
    assert set(pivot.columns) == {"A10G", "L40S"} and revisions["A10G"].equals(revisions["L40S"])
    frame["speedup_l40s_vs_a10"] = frame["model_id"].map(
        pivot["A10G"] / pivot["L40S"]
    )
    frame["cost_ratio_l40s_vs_a10"] = frame["model_id"].map(
        costs["L40S"] / costs["A10G"]
    )
    path = output / "summary.csv"
    frame.to_csv(path, index=False)
    print(frame.round(3).to_string(index=False))
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path, help="smoke run used as paired prompt set")
    args = parser.parse_args()
    run(args.run_dir)


if __name__ == "__main__":
    main()
