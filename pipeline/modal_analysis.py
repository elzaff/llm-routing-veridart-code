"""Run saved routing analysis on Modal CPU workers."""

from __future__ import annotations

import json
import os
import time

import modal

APP_NAME = "kp-llm-routing-analysis"
VOLUME_NAME = "kp-llm-routing-analysis"
volume = modal.Volume.from_name(VOLUME_NAME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy==2.3.4",
        "pandas==3.0.3",
        "scipy==1.16.2",
        "scikit-learn==1.7.2",
        "PyYAML==6.0.3",
        "threadpoolctl==3.6.0",
        "matplotlib==3.11.2",
    )
    .add_local_python_source("pipeline")
)
app = modal.App(APP_NAME)


@app.function(
    image=image,
    cpu=8.0,
    memory=32768,
    timeout=86400,
    volumes={"/data": volume},
)
def analyze_saved_run(run_name: str = "main") -> dict[str, str]:
    from pathlib import Path

    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    from pipeline.run import evaluate_saved_runs

    if Path(run_name).name != run_name or run_name in {".", ".."}:
        raise ValueError("run_name must be one volume directory")
    root = f"/data/{run_name}"
    required = ("runs.jsonl", "tasks.jsonl", "models.yaml", "experiment.yaml")
    missing = [name for name in required if not os.path.isfile(f"{root}/{name}")]
    if missing:
        raise FileNotFoundError(f"missing Modal analysis inputs: {missing}")
    result = evaluate_saved_runs(
        f"{root}/runs.jsonl",
        f"{root}/tasks.jsonl",
        f"{root}/models.yaml",
        f"{root}/experiment.yaml",
        root,
        light=True,
        workers=8,
        tune_knn=False,
    )
    with open(f"{root}/analysis_options.json", "w", encoding="utf-8") as stream:
        json.dump(
            {
                "device": "Modal CPU",
                "run_name": run_name,
                "workers": 8,
                "tune_knn": False,
                "light": True,
            },
            stream,
            indent=2,
        )
    from pipeline.extra_experiments import truncation_table

    truncation_table(Path(root)).to_csv(f"{root}/truncation.csv", index=False)
    volume.commit()
    if not os.path.isfile(result["summary"]) or not os.path.isfile(f"{root}/truncation.csv"):
        raise RuntimeError("saved-run analysis outputs were not written")
    return result


@app.function(
    image=image,
    cpu=2.0,
    memory=4096,
    timeout=600,
    volumes={"/data": volume},
)
def paired_model_bootstrap(
    run_name: str = "version_control",
    instruct_model: str = "qwen3-4b",
    base_model: str = "qwen3-4b-original",
    samples: int = 10000,
    seed: int = 42,
) -> dict[str, float | int | str]:
    from pathlib import Path

    import pandas as pd
    from pipeline.evaluate import paired_bootstrap

    if Path(run_name).name != run_name or run_name in {".", ".."}:
        raise ValueError("run_name must be one volume directory")
    path = Path("/data") / run_name / "runs.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    runs = pd.read_json(path, lines=True)
    runs["pass"] = pd.to_numeric(runs["full_tests_ok"], errors="coerce").fillna(0.0)
    per_task = runs.groupby(["task_id", "model_id"])["pass"].mean().unstack()
    paired = per_task[[instruct_model, base_model]].dropna()
    if paired.empty:
        raise ValueError("no tasks contain results for both models")
    difference, low, high = paired_bootstrap(
        paired[instruct_model], paired[base_model], samples=samples, seed=seed
    )
    result = {
        "tasks": len(paired),
        "runs_per_model": int(runs.groupby("model_id").size().min()),
        "instruct_model": instruct_model,
        "base_model": base_model,
        "instruct_pass_rate": float(paired[instruct_model].mean()),
        "base_pass_rate": float(paired[base_model].mean()),
        "instruct_minus_base": difference,
        "paired_bootstrap_95_low": low,
        "paired_bootstrap_95_high": high,
        "bootstrap_samples": samples,
    }
    output = path.with_name("paired_bootstrap_model_versions.csv")
    pd.DataFrame([result]).to_csv(output, index=False)
    volume.commit()
    return {**result, "output": str(output)}


@app.function(
    image=image,
    cpu=8.0,
    memory=32768,
    timeout=3600,
    volumes={"/data": volume},
)
def run_routerbench_baseline() -> dict[str, str]:
    from pathlib import Path
    from pipeline.llmrouterbench_baseline import run

    paths = run(Path("/data/main"))
    if not all(Path(path).is_file() for path in paths):
        raise RuntimeError("LLMRouterBench baseline outputs were not written")
    volume.commit()
    return {Path(path).name: str(path) for path in paths}


@app.function(
    image=image,
    cpu=8.0,
    memory=32768,
    block_network=True,
    timeout=86400,
    volumes={"/data": volume},
)
def run_mentor2_analysis() -> dict[str, str]:
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from pipeline.execution import evaluate_candidate
    from pipeline.extra_experiments import mentor2_report
    from pipeline.schema import Task

    def execute_tests(jobs, timeout_seconds):
        def execute(job):
            task_data, text = job
            started = time.perf_counter()
            result = evaluate_candidate(Task.from_dict(task_data), text, timeout_seconds=timeout_seconds)
            return {"seconds": time.perf_counter() - started, "sample_ok": result.compile_ok and result.sample_tests_ok}

        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(execute, jobs))

    root = Path("/data/main")
    api_dir = root.with_name("main_api_featherless_2026-11-11")
    mentor2_report(root, "qwen3-8b", "tfidf", sample_test_executor=execute_tests)
    volume.commit()
    required = (
        "cascade.csv",
        "lambda_sweep.csv",
        "sweep_summary.csv",
        "price_ratio.csv",
        "price_ratio.png",
        "cost_vs_quality.png",
        "request_latency.csv",
        "sample_test_timing.csv",
        "sample_test_cost.csv",
        "joint_policy_api.csv",
    )
    missing = [name for name in required if not (api_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"missing mentor analysis outputs: {missing}")
    return {name: str(api_dir / name) for name in required}


@app.local_entrypoint()
def main() -> None:
    print(analyze_saved_run.remote())
