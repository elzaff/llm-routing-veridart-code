"""Run candidate code in a Modal sandbox instead of on the laptop.

One CPU per container and no network, so time limits do not depend on what the
laptop is doing and model output cannot touch it. pandas and numpy are pinned for
DS-1000. Re-execute a finished run and compare labels:

MODAL_PROFILE=riset-kp python -m pipeline.modal_exec runs/full2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import modal

from .datasets import load_tasks
from .execution import evaluate_candidate
from .schema import ExecutionResult, Task

CHUNK = 50

image = (
    modal.Image.debian_slim(python_version="3.11")  # execution.py runs `python -P`, new in 3.11
    .uv_pip_install(
        "numpy==1.26.4",
        "pandas==1.5.3",
        "scipy==1.11.4",
        "scikit-learn==1.3.2",
        "matplotlib==3.8.4",
        "seaborn==0.13.2",
        "pillow==10.4.0",
        "gensim==4.3.3",
        "tensorflow-cpu==2.15.1",
        "torch==2.2.2",
    )
    .add_local_python_source("pipeline")
)
app = modal.App("kp-llm-routing-exec")


@app.function(image=image, cpu=1.0, memory=4096, block_network=True, timeout=3600, max_containers=64)
def execute_chunk(chunk: list[tuple[dict, str]], timeout_seconds: float) -> list[dict]:
    return [
        evaluate_candidate(Task.from_dict(task), text, timeout_seconds=timeout_seconds).to_dict()
        for task, text in chunk
    ]


@app.function(image=image, cpu=1.0, memory=4096, block_network=True, timeout=3600, max_containers=64)
def execute_sample_chunk(chunk: list[tuple[dict, str]], timeout_seconds: float) -> list[dict]:
    rows = []
    for task, text in chunk:
        started = time.perf_counter()
        result = evaluate_candidate(Task.from_dict(task), text, timeout_seconds=timeout_seconds)
        rows.append(
            {
                "seconds": time.perf_counter() - started,
                "sample_ok": result.compile_ok and result.sample_tests_ok,
            }
        )
    return rows


def execute_all(jobs: list[tuple[Task, str]], timeout_seconds: float) -> list[ExecutionResult]:
    """Results in job order. Needs a Modal profile; costs CPU time, not GPU."""
    rows = [(task.to_dict(), text) for task, text in jobs]
    chunks = [rows[start : start + CHUNK] for start in range(0, len(rows), CHUNK)]
    with modal.enable_output(), app.run():
        results = execute_chunk.starmap((chunk, timeout_seconds) for chunk in chunks)
        return [ExecutionResult(**row) for part in results for row in part]


def execute_sample_tests(jobs: list[tuple[dict, str]], timeout_seconds: float) -> list[dict]:
    chunks = [jobs[start : start + CHUNK] for start in range(0, len(jobs), CHUNK)]
    with modal.enable_output(), app.run():
        results = execute_sample_chunk.starmap((chunk, timeout_seconds) for chunk in chunks)
        return [row for part in results for row in part]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    tasks = {task.task_id: task for task in load_tasks(run_dir / "tasks.jsonl")}
    rows = [
        json.loads(line)
        for line in (run_dir / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    jobs = [
        (tasks[row["task_id"]], Path(row["raw_output_path"]).read_text(encoding="utf-8"))
        for row in rows
    ]
    results = execute_all(jobs, args.timeout)
    changed = 0
    with (run_dir / "runs_sandbox.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row, result in zip(rows, results):
            changed += row["full_tests_ok"] != result.full_tests_ok
            truncated = str(row["error"]).startswith("truncated")
            row.update(
                compile_ok=result.compile_ok,
                sample_tests_ok=result.sample_tests_ok,
                full_tests_ok=result.full_tests_ok,
                passed_tests=result.passed_tests,
                total_tests=result.total_tests,
                error=("truncated; " if truncated else "") + result.error,
            )
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"{changed}/{len(rows)} labels changed -> {run_dir / 'runs_sandbox.jsonl'}")


if __name__ == "__main__":
    main()
