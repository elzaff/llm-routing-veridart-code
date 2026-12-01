"""Experiment runners: matrix generation, aggregation, CV, and demo."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .backends import GenerationResult, MockBackend, ModelBackend
from .config import ExperimentConfig, load_experiment, load_models
from .cost import compute_cost
from .datasets import (
    audit_tasks,
    dedup_tasks,
    load_tasks,
    make_synthetic_tasks,
    read_jsonl,
    save_tasks,
    validate_tasks,
)
from .evaluate import (
    aggregate_runs,
    apgr_curve,
    bootstrap_summary,
    evaluate_ablations,
    evaluate_cv,
    evaluate_verifier,
    paired_tests,
    summarize_results,
)
from .execution import evaluate_candidate
from .prompts import render_prompt
from .schema import ExecutionResult, ModelSpec, RunRecord, Task


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _write_run(stream, record: RunRecord) -> None:
    stream.write(
        json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
    )


def run_matrix(
    tasks: list[Task],
    models: list[ModelSpec],
    backend: ModelBackend,
    config: ExperimentConfig,
    output_dir: str | Path,
    split: str = "cv",
    fold: int | None = None,
    verbose: bool = False,
) -> tuple[pd.DataFrame, Path]:
    output = Path(output_dir)
    raw_dir = output / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    runs_path = output / "runs.jsonl"
    records: list[RunRecord] = []
    total = len(tasks) * len(models) * config.repeats
    counter = 0
    started = time.perf_counter()
    with runs_path.open("w", encoding="utf-8", newline="\n") as stream:
        for task in tasks:
            prompt = render_prompt(task)
            for model in models:
                for run_id in range(config.repeats):
                    counter += 1
                    try:
                        generation = backend.generate(
                            task,
                            model,
                            prompt,
                            temperature=config.temperature,
                            top_p=config.top_p,
                            max_tokens=config.max_tokens,
                            seed=config.seed + run_id,
                            run_id=run_id,
                        )
                        execution = evaluate_candidate(
                            task,
                            generation.text,
                            timeout_seconds=config.execution_timeout_seconds,
                        )
                        cost = compute_cost(
                            model,
                            generation.prompt_tokens,
                            generation.output_tokens,
                            generation.reasoning_tokens,
                            generation.ttft_ms,
                            generation.total_latency_ms,
                        )
                        error = execution.error
                    except Exception as exc:  # keep the matrix running
                        generation = GenerationResult(
                            text="",
                            model_id=model.model_id,
                            prompt_tokens=0,
                            output_tokens=0,
                            reasoning_tokens=0,
                            ttft_ms=0.0,
                            total_latency_ms=0.0,
                            finish_reason="error",
                            raw={"error": repr(exc)},
                        )
                        execution = ExecutionResult(
                            compile_ok=False,
                            sample_tests_ok=False,
                            full_tests_ok=False,
                            passed_tests=0,
                            total_tests=len(task.tests),
                            sample_passed=0,
                            sample_total=len(task.sample_tests),
                            error=repr(exc),
                        )
                        cost = compute_cost(model, 0, 0, 0, 0.0, 0.0)
                        error = repr(exc)

                    raw_path = (
                        raw_dir
                        / _safe_name(task.task_id)
                        / _safe_name(model.model_id)
                        / f"run_{run_id}.txt"
                    )
                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    raw_path.write_text(generation.text, encoding="utf-8")
                    record = RunRecord(
                        task_id=task.task_id,
                        dataset=task.dataset,
                        task_type=task.task_type,
                        split=split,
                        fold=fold,
                        model_id=model.model_id,
                        model_version=model.version,
                        hosting=model.hosting,
                        run_id=run_id,
                        temperature=config.temperature,
                        top_p=config.top_p,
                        max_tokens=config.max_tokens,
                        prompt_tokens=generation.prompt_tokens,
                        output_tokens=generation.output_tokens,
                        reasoning_tokens=generation.reasoning_tokens,
                        ttft_ms=generation.ttft_ms,
                        total_latency_ms=generation.total_latency_ms,
                        tokens_per_second=generation.tokens_per_second,
                        compile_ok=execution.compile_ok,
                        sample_tests_ok=execution.sample_tests_ok,
                        full_tests_ok=execution.full_tests_ok,
                        passed_tests=execution.passed_tests,
                        total_tests=execution.total_tests,
                        cost_usd=cost.total_usd,
                        cost_source=cost.source,
                        price_snapshot_date=config.price_snapshot_date,
                        raw_output_path=str(raw_path),
                        error=error,
                    )
                    records.append(record)
                    _write_run(stream, record)
                    if verbose and (
                        counter == 1 or counter % 20 == 0 or counter == total
                    ):
                        elapsed = time.perf_counter() - started
                        print(
                            f"[{counter}/{total}] {task.task_id} / {model.model_id} / run {run_id} ({elapsed:.1f}s)"
                        )
    frame = pd.DataFrame([record.to_dict() for record in records])
    return frame, runs_path


def run_experiment(
    tasks: list[Task],
    models: list[ModelSpec],
    backend: ModelBackend,
    config: ExperimentConfig,
    output_dir: str | Path,
    embedder_name: str = "tfidf",
    strongest_model_id: str | None = None,
    verbose: bool = True,
) -> dict[str, str]:
    if not tasks:
        raise ValueError("no tasks supplied")
    errors = validate_tasks(tasks)
    if errors:
        raise ValueError("task validation failed:\n" + "\n".join(errors))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tasks, duplicates = dedup_tasks(list(tasks))
    pd.DataFrame(duplicates, columns=["kept_task_id", "dropped_task_id"]).to_csv(
        output / "duplicates.csv", index=False
    )
    if verbose and duplicates:
        print(f"dropped {len(duplicates)} duplicate task(s); see duplicates.csv")
    (output / "experiment.json").write_text(
        json.dumps(asdict(config), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output / "models.json").write_text(
        json.dumps(
            {
                "price_snapshot_date": config.price_snapshot_date,
                "models": [model.to_dict() for model in models],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    save_tasks(output / "tasks.jsonl", tasks)
    audit_tasks(tasks).to_csv(output / "task_audit.csv", index=False)
    runs, runs_path = run_matrix(
        tasks,
        models,
        backend,
        config,
        output,
        verbose=verbose,
    )
    aggregate = aggregate_runs(runs, tasks)
    aggregate.to_csv(output / "aggregate.csv", index=False)
    task_frame = pd.DataFrame([task.to_dict() for task in tasks])
    results, per_task = evaluate_cv(
        aggregate,
        task_frame,
        models,
        config,
        embedder_name=embedder_name,
        strongest_model_id=strongest_model_id,
        return_per_task=True,
    )
    results.to_csv(output / "results.csv", index=False)
    summary = summarize_results(results)
    summary.to_csv(output / "summary.csv", index=False)
    _write_task_statistics(per_task, config, output)
    _write_ablations(
        aggregate, task_frame, models, config, output, embedder_name, strongest_model_id
    )
    _write_verifier(
        runs, aggregate, task_frame, models, config, output, embedder_name, strongest_model_id
    )
    apgr_rows = []
    for split, group in results.loc[results["policy"] == "router"].groupby("split"):
        area, crossing = apgr_curve(group, target_pgr=0.9)
        apgr_rows.append({"split": split, "apgr": area, "cpt_at_pgr_0.9": crossing})
    pd.DataFrame(apgr_rows).to_csv(output / "apgr.csv", index=False)
    return {
        "output_dir": str(output),
        "config": str(output / "experiment.json"),
        "models": str(output / "models.json"),
        "runs": str(runs_path),
        "aggregate": str(output / "aggregate.csv"),
        "results": str(output / "results.csv"),
        "summary": str(output / "summary.csv"),
        "bootstrap": str(output / "bootstrap.csv"),
        "per_task": str(output / "per_task.csv"),
        "paired": str(output / "paired.csv"),
        "ablations": str(output / "ablations_summary.csv"),
        "verifier": str(output / "verifier_summary.csv"),
        "apgr": str(output / "apgr.csv"),
    }


def _write_task_statistics(
    per_task: pd.DataFrame, config: ExperimentConfig, output: Path
) -> None:
    per_task.to_csv(output / "per_task.csv", index=False)
    bootstrap_summary(
        per_task,
        samples=config.bootstrap_samples,
        confidence=config.confidence,
        seed=config.seed,
    ).to_csv(output / "bootstrap.csv", index=False)
    for reference, name in (
        ("router", "paired.csv"),
        ("router_tuned", "paired_tuned.csv"),
        ("router_lambda", "paired_lambda.csv"),
        ("router_knn_lambda", "paired_knn.csv"),
    ):
        paired_tests(
            per_task,
            reference=reference,
            samples=config.bootstrap_samples,
            seed=config.seed,
        ).to_csv(output / name, index=False)


def _write_ablations(
    aggregate: pd.DataFrame,
    task_frame: pd.DataFrame,
    models: list[ModelSpec],
    config: ExperimentConfig,
    output: Path,
    embedder_name: str = "tfidf",
    strongest_model_id: str | None = None,
) -> None:
    ablations = evaluate_ablations(
        aggregate,
        task_frame,
        models,
        config,
        embedder_name=embedder_name,
        strongest_model_id=strongest_model_id,
    )
    ablations.to_csv(output / "ablations.csv", index=False)
    summarize_results(ablations).to_csv(output / "ablations_summary.csv", index=False)


def _write_verifier(
    runs: pd.DataFrame,
    aggregate: pd.DataFrame,
    task_frame: pd.DataFrame,
    models: list[ModelSpec],
    config: ExperimentConfig,
    output: Path,
    embedder_name: str = "tfidf",
    strongest_model_id: str | None = None,
) -> None:
    for tune_knn, stem in ((False, "verifier"), (True, "verifier_knn")):
        verifier = evaluate_verifier(
            runs,
            aggregate,
            task_frame,
            models,
            config,
            embedder_name=embedder_name,
            strongest_model_id=strongest_model_id,
            tune_knn=tune_knn,
        )
        verifier.to_csv(output / f"{stem}.csv", index=False)
        summarize_results(verifier).to_csv(output / f"{stem}_summary.csv", index=False)


def default_demo_models() -> list[ModelSpec]:
    return [
        ModelSpec(
            model_id="demo-small",
            family="demo",
            hosting="api",
            version="2026-10",
            price_input_per_mtok=0.05,
            price_output_per_mtok=0.10,
            mock_quality={
                "function_writing": 0.35,
                "algorithm": 0.40,
                "code_reasoning": 0.45,
                "data_science": 0.50,
                "bug_fixing": 0.40,
            },
        ),
        ModelSpec(
            model_id="demo-medium",
            family="demo",
            hosting="api",
            version="2026-10",
            price_input_per_mtok=0.15,
            price_output_per_mtok=0.30,
            mock_quality={
                "function_writing": 0.55,
                "algorithm": 0.60,
                "code_reasoning": 0.60,
                "data_science": 0.65,
                "bug_fixing": 0.60,
            },
        ),
        ModelSpec(
            model_id="demo-large",
            family="demo",
            hosting="api",
            version="2026-10",
            price_input_per_mtok=0.60,
            price_output_per_mtok=1.20,
            mock_quality={
                "function_writing": 0.75,
                "algorithm": 0.80,
                "code_reasoning": 0.80,
                "data_science": 0.85,
                "bug_fixing": 0.80,
            },
        ),
        ModelSpec(
            model_id="demo-reasoning",
            family="demo",
            hosting="api",
            version="2026-10",
            price_input_per_mtok=1.00,
            price_output_per_mtok=2.00,
            is_reasoning=True,
            reasoning_in_output=True,
            mock_quality={
                "function_writing": 0.82,
                "algorithm": 0.86,
                "code_reasoning": 0.88,
                "data_science": 0.90,
                "bug_fixing": 0.85,
            },
        ),
        ModelSpec(
            model_id="demo-api",
            family="demo",
            hosting="api",
            version="2026-10",
            price_input_per_mtok=0.25,
            price_output_per_mtok=0.50,
            mock_quality={
                "function_writing": 0.65,
                "algorithm": 0.70,
                "code_reasoning": 0.72,
                "data_science": 0.75,
                "bug_fixing": 0.70,
            },
        ),
    ]


def run_demo(
    output_dir: str | Path = "runs/demo",
    repeats: int = 3,
    verbose: bool = True,
) -> dict[str, str]:
    config = ExperimentConfig(
        seed=7,
        folds=4,
        repeats=repeats,
        temperature=0.2,
        top_p=0.95,
        max_tokens=512,
        k=3,
        kappa=2.0,
        tau=0.65,
        bootstrap_samples=300,
        price_snapshot_date="2026-10-20",
        strongest_model_id="demo-reasoning",
    )
    tasks = make_synthetic_tasks()
    models = default_demo_models()
    backend = MockBackend(seed=config.seed)
    return run_experiment(
        tasks,
        models,
        backend,
        config,
        output_dir=output_dir,
        embedder_name="tfidf",
        verbose=verbose,
    )


def load_runs(path: str | Path) -> pd.DataFrame:
    return pd.DataFrame(read_jsonl(path))


def evaluate_saved_runs(
    runs_path: str | Path,
    tasks_path: str | Path,
    models_path: str | Path,
    config_path: str | Path | None,
    output_dir: str | Path,
    embedder_name: str = "tfidf",
    light: bool = False,
    workers: int = 1,
    tune_knn: bool = True,
) -> dict[str, str]:
    runs = load_runs(runs_path)
    tasks = load_tasks(tasks_path)
    models = load_models(models_path)
    config = load_experiment(config_path)
    aggregate = aggregate_runs(runs, tasks)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    aggregate.to_csv(output / "aggregate.csv", index=False)
    task_frame = pd.DataFrame([task.to_dict() for task in tasks])
    results, per_task = evaluate_cv(
        aggregate,
        task_frame,
        models,
        config,
        embedder_name=embedder_name,
        return_per_task=True,
        workers=workers,
        tune_knn=tune_knn,
    )
    results.to_csv(output / "results.csv", index=False)
    summarize_results(results).to_csv(output / "summary.csv", index=False)
    _write_task_statistics(per_task, config, output)
    if not light:
        _write_ablations(aggregate, task_frame, models, config, output, embedder_name)
        _write_verifier(runs, aggregate, task_frame, models, config, output, embedder_name)
    apgr_rows = []
    for split, group in results.loc[results["policy"] == "router"].groupby("split"):
        area, crossing = apgr_curve(group, target_pgr=0.9)
        apgr_rows.append({"split": split, "apgr": area, "cpt_at_pgr_0.9": crossing})
    pd.DataFrame(apgr_rows).to_csv(output / "apgr.csv", index=False)
    return {
        "output_dir": str(output),
        "results": str(output / "results.csv"),
        "summary": str(output / "summary.csv"),
        "bootstrap": str(output / "bootstrap.csv"),
        "per_task": str(output / "per_task.csv"),
        "paired": str(output / "paired.csv"),
        "ablations": str(output / "ablations_summary.csv"),
        "verifier": str(output / "verifier_summary.csv"),
        "apgr": str(output / "apgr.csv"),
    }
