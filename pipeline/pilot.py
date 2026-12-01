"""Pilot: real models on Modal -> execution labels -> the usual evaluation.

1. stratified sample of tasks per task type (after dedup),
2. one batched vLLM call per model on Modal (all models in parallel),
3. every sample executed locally against sample + full tests,
4. runs.jsonl written in the normal schema and fed to ``evaluate_saved_runs``.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from .config import ExperimentConfig
from .cost import compute_cost
from .datasets import dedup_tasks, load_tasks, save_tasks
from .execution import evaluate_candidate
from .prompts import render_prompt
from .run import _safe_name, evaluate_saved_runs
from .schema import ExecutionResult, ModelSpec, RunRecord, Task


def sample_tasks(tasks: list[Task], per_type: int, seed: int) -> list[Task]:
    tasks, _ = dedup_tasks(tasks)
    rng = random.Random(seed)
    picked: list[Task] = []
    for task_type in sorted({task.task_type for task in tasks}):
        pool = [task for task in tasks if task.task_type == task_type]
        rng.shuffle(pool)
        picked += pool[:per_type]
    return picked


def pilot_models(keys: list[str]) -> list[ModelSpec]:
    from .modal_batch import CONTEXT_WINDOWS, GPU_USD_PER_SECOND, POOL, THINKING

    return [
        ModelSpec(
            model_id=key,
            family=key.split("-")[0],
            hosting="self_hosted",
            version=POOL[THINKING.get(key, key)][1] or "",
            gpu_cost_per_second=GPU_USD_PER_SECOND["A10G"],  # replaced by the GPU that ran
            # Latency below is already amortised over the batch, so no extra
            # concurrency or utilisation discount.
            gpu_utilization=1.0,
            serving_concurrency=1,
            context_window=CONTEXT_WINDOWS[THINKING.get(key, key)],
            is_reasoning=key in THINKING,
            notes=f"{POOL[THINKING.get(key, key)][0]} on Modal, vLLM 0.21 offline batch",
        )
        for key in keys
    ]


def _collect(call_id: str, attempts: int = 60) -> dict:
    import modal

    for attempt in range(attempts):
        try:
            return modal.FunctionCall.from_id(call_id).get()
        except (modal.exception.ConnectionError, OSError) as exc:
            # ponytail: fixed back-off; the call itself keeps running on Modal.
            print(f"waiting for {call_id} ({exc!r}); retry {attempt + 1}/{attempts}")
            time.sleep(30)
    raise RuntimeError(f"could not collect {call_id}; rerun the pilot command to resume")


def run_pilot(
    tasks_path: str | Path,
    output_dir: str | Path,
    keys: list[str],
    per_type: int,
    config: ExperimentConfig,
    workers: int = 8,
    sandbox: bool = False,
    gpu: str = "A10",
    think_max_tokens: int | None = None,
    skip_analysis: bool = False,
    shard_index: int = 0,
    num_shards: int = 1,
) -> dict[str, str]:
    import modal

    from . import modal_batch

    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise ValueError(f"invalid shard {shard_index}/{num_shards}")
    output = Path(output_dir)
    (output / "raw").mkdir(parents=True, exist_ok=True)
    loaded_tasks = load_tasks(tasks_path)
    tasks = sample_tasks(loaded_tasks, per_type, config.seed) if per_type > 0 else loaded_tasks
    if num_shards > 1:
        tasks = [task for idx, task in enumerate(tasks) if idx % num_shards == shard_index]
    prompts = [render_prompt(task) for task in tasks]
    models = pilot_models(keys)
    save_tasks(output / "tasks.jsonl", tasks)
    (output / "experiment.yaml").write_text(
        yaml.safe_dump({k: v for k, v in config.__dict__.items() if k != "extra"}),
        encoding="utf-8",
    )
    print(f"{len(tasks)} tasks x {len(keys)} models x {config.repeats} runs")

    # The app is deployed (`modal deploy pipeline/modal_batch.py`), so spawned calls
    # keep running on Modal when this laptop drops offline or shuts down. Call ids
    # are saved; rerunning the same command collects results instead of regenerating.
    calls_path = output / "calls.json"
    signature = hashlib.sha256("\n".join(prompts).encode("utf-8")).hexdigest()[:16]
    saved = json.loads(calls_path.read_text(encoding="utf-8")) if calls_path.exists() else {}
    if saved.get("signature") != signature:
        saved = {"signature": signature, "calls": {}}
    if think_max_tokens is not None and think_max_tokens < 1:
        raise ValueError("think_max_tokens must be positive")
    small = modal.Function.from_name(modal_batch.APP_NAME, "generate_batch")
    large = modal.Function.from_name(modal_batch.APP_NAME, "generate_batch_large")
    l40s = modal.Function.from_name(modal_batch.APP_NAME, "generate_batch_l40s") if gpu == "L40S" else None
    limits = {
        key: (think_max_tokens or modal_batch.THINK_MAX_TOKENS)
        if key in modal_batch.THINKING else config.max_tokens
        for key in keys
    }
    for key in keys:
        if key not in saved["calls"]:
            base = modal_batch.THINKING.get(key, key)
            if gpu == "L40S" and base in modal_batch.LARGE:
                raise ValueError(f"{base} is not configured for a single L40S")
            function = l40s if l40s is not None else (large if base in modal_batch.LARGE else small)
            call = function.spawn(key, prompts, config.repeats, limits[key], config.seed)
            saved["calls"][key] = call.object_id
            calls_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            print(f"spawned {key}: {call.object_id}")
    batches = {key: _collect(saved["calls"][key]) for key in keys}

    timing = {
        key: {k: v for k, v in batch.items() if k != "results"}
        for key, batch in batches.items()
    }
    (output / "modal_timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    for model in models:
        model.version = timing[model.model_id]["revision"]
        model.gpu_cost_per_second = modal_batch.GPU_USD_PER_SECOND[timing[model.model_id]["gpu"]]
        model.notes += f" ({timing[model.model_id]['device']})"
    (output / "models.yaml").write_text(
        yaml.safe_dump(
            {
                "price_snapshot_date": config.price_snapshot_date,
                "models": [model.to_dict() for model in models],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    jobs = []
    for model in models:
        batch = batches[model.model_id]
        # Batch GPU time is shared in proportion to output tokens (decode dominates),
        # so long answers cost more than short ones from the same model.
        total_tokens = sum(
            max(sample["output_tokens"], 1)
            for result in batch["results"]
            for sample in result["samples"]
        )
        ms_per_token = batch["generate_seconds"] * 1000.0 / max(total_tokens, 1)
        for task, result in zip(tasks, batch["results"]):
            for run_id, sample in enumerate(result["samples"]):
                sample_ms = ms_per_token * max(sample["output_tokens"], 1)
                jobs.append((task, model, run_id, result["prompt_tokens"], sample, sample_ms))

    def run_local(job) -> ExecutionResult:
        return evaluate_candidate(
            job[0], job[4]["text"], timeout_seconds=config.execution_timeout_seconds
        )

    def record(job, result: ExecutionResult) -> RunRecord:
        task, model, run_id, prompt_tokens, sample, per_sample_ms = job
        raw_path = output / "raw" / _safe_name(task.task_id) / model.model_id / f"run_{run_id}.txt"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(sample["text"], encoding="utf-8")
        reasoning_tokens = sample.get("reasoning_tokens", 0)
        cost = compute_cost(
            model, prompt_tokens, sample["output_tokens"], reasoning_tokens, 0.0, per_sample_ms
        )
        error = result.error
        if sample["finish_reason"] == "length":
            error = "truncated; " + error
        return RunRecord(
            task_id=task.task_id,
            dataset=task.dataset,
            task_type=task.task_type,
            split="cv",
            fold=None,
            model_id=model.model_id,
            model_version=model.version,
            hosting=model.hosting,
            run_id=run_id,
            temperature=modal_batch.SAMPLING[model.model_id]["temperature"],
            top_p=modal_batch.SAMPLING[model.model_id]["top_p"],
            max_tokens=limits[model.model_id],
            prompt_tokens=prompt_tokens,
            output_tokens=sample["output_tokens"],
            reasoning_tokens=reasoning_tokens,
            ttft_ms=0.0,  # not observable in offline batch mode
            total_latency_ms=per_sample_ms,
            tokens_per_second=sample["output_tokens"] / max(per_sample_ms / 1000.0, 1e-9),
            compile_ok=result.compile_ok,
            sample_tests_ok=result.sample_tests_ok,
            full_tests_ok=result.full_tests_ok,
            passed_tests=result.passed_tests,
            total_tests=result.total_tests,
            cost_usd=cost.total_usd,
            cost_source=cost.source + "_amortised_batch",
            price_snapshot_date=config.price_snapshot_date,
            raw_output_path=str(raw_path),
            error=error,
            finish_reason=str(sample.get("finish_reason", "")),
        )

    if sandbox:
        from .modal_exec import execute_all

        results = execute_all(
            [(job[0], job[4]["text"]) for job in jobs], config.execution_timeout_seconds
        )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_local, jobs))
    records = [record(job, result) for job, result in zip(jobs, results)]
    with (output / "runs.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
    print(f"executed {len(records)} samples")
    if skip_analysis:
        return {name: str(output / f"{name}.jsonl") for name in ("runs", "tasks")}
    return evaluate_saved_runs(
        output / "runs.jsonl",
        output / "tasks.jsonl",
        output / "models.yaml",
        output / "experiment.yaml",
        output,
    )
