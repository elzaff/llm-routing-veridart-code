"""Fast unit tests for Week 9 SOTA pre-routers and VeriDART-Code (synthetic 30-task fixture)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from pipeline.router import compute_rci
from pipeline.schema import Task
from pipeline.week9_pre_routers import evaluate_week9_pre_routers, extract_ast_code_features
from pipeline.week9_veridart import (
    _code_ast_sig,
    _parse_crux_literal,
    build_draft_feature_table,
    evaluate_veridart,
)


def _make_synthetic_run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "synth_run"
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    task_specs = []
    types = ["function_writing", "bug_fixing", "algorithm", "data_science", "code_reasoning"]
    datasets = {
        "function_writing": "humaneval_plus",
        "bug_fixing": "humanevalfix",
        "algorithm": "livecodebench",
        "data_science": "ds1000",
        "code_reasoning": "cruxeval_o",
    }
    for i in range(30):
        tt = types[i % 5]
        ds = datasets[tt]
        if tt == "code_reasoning":
            desc = f"Predict the exact value returned by f({i}) for:\n```python\ndef f(x):\n    return x + 1\n```\nAnswer with `ANSWER = <value>`."
            sig = "def f(x):"
        else:
            desc = f"Write function solve_{i}(n) with loop for dynamic programming if n < 10^5.\n```python\ndef solve_{i}(n):\n    for k in range(n):\n        if k % 2 == 0:\n            pass\n```"
            sig = f"def solve_{i}(n: int) -> int:"
        task_specs.append({
            "task_id": f"{ds}/t{i}",
            "dataset": ds,
            "task_type": tt,
            "prompt": desc,
            "description": desc,
            "signature": sig,
            "examples": ">>> solve(2)\n1",
            "sample_tests": ["assert True"],
            "tests": ["assert True"],
            "metadata": {"group": f"grp_{i}"},
        })

    (run_dir / "tasks.jsonl").write_text(
        "\n".join(json.dumps(t) for t in task_specs) + "\n", encoding="utf-8"
    )
    models = [
        {"model_id": "m_cheap", "family": "qwen3", "hosting": "self_hosted", "gpu_cost_per_second": 0.0003},
        {"model_id": "m_mid", "family": "qwen3", "hosting": "self_hosted", "gpu_cost_per_second": 0.0003},
        {"model_id": "m_strong", "family": "qwen3", "hosting": "self_hosted", "gpu_cost_per_second": 0.0005},
    ]
    (run_dir / "models.yaml").write_text(
        yaml.safe_dump({"price_snapshot_date": "2026-11-10", "models": models}), encoding="utf-8"
    )
    (run_dir / "experiment.yaml").write_text(
        yaml.safe_dump({"folds": 3, "repeats": 3, "seed": 42, "max_tokens": 8192}), encoding="utf-8"
    )

    run_rows = []
    for i, t in enumerate(task_specs):
        tid = t["task_id"]
        tt = t["task_type"]
        ds = t["dataset"]
        for m_idx, mid in enumerate(["m_cheap", "m_mid", "m_strong"]):
            cost = 0.0001 * (m_idx + 1)
            for rid in range(3):
                # Pattern: cheap excels on even tasks & agrees; strong excels on odd tasks
                if mid == "m_cheap":
                    full_ok = (i % 2 == 0)
                    samp_ok = full_ok or (i % 6 == 1)  # occasional false accept on sample test
                    text = (
                        f"ANSWER = {i + 1}"
                        if tt == "code_reasoning" and full_ok
                        else (f"ANSWER = {i + rid}" if tt == "code_reasoning" else f"```python\ndef solve_{i}(n):\n    return {i if full_ok else rid}\n```")
                    )
                elif mid == "m_mid":
                    full_ok = (i % 3 == 0)
                    samp_ok = full_ok
                    text = f"ANSWER = {i + 1}" if tt == "code_reasoning" else f"def solve_{i}(n):\n    return {i}"
                else:
                    full_ok = True
                    samp_ok = True
                    text = f"ANSWER = {i + 1}" if tt == "code_reasoning" else f"def solve_{i}(n):\n    return {i}"

                rpath = raw_dir / tid.replace("/", "_") / mid / f"run_{rid}.txt"
                rpath.parent.mkdir(parents=True, exist_ok=True)
                rpath.write_text(text, encoding="utf-8")
                run_rows.append({
                    "task_id": tid,
                    "dataset": ds,
                    "task_type": tt,
                    "split": "cv",
                    "fold": None,
                    "model_id": mid,
                    "model_version": "v1",
                    "hosting": "self_hosted",
                    "run_id": rid,
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "max_tokens": 8192,
                    "prompt_tokens": 100,
                    "output_tokens": 50 * (m_idx + 1),
                    "reasoning_tokens": 0,
                    "ttft_ms": 0.0,
                    "total_latency_ms": 100.0 * (m_idx + 1),
                    "tokens_per_second": 500.0,
                    "compile_ok": True,
                    "sample_tests_ok": samp_ok,
                    "full_tests_ok": full_ok,
                    "passed_tests": int(full_ok),
                    "total_tests": 1,
                    "cost_usd": cost,
                    "cost_source": "test",
                    "price_snapshot_date": "2026-11-10",
                    "raw_output_path": str(rpath),
                    "error": "",
                    "finish_reason": "stop",
                })

    (run_dir / "runs.jsonl").write_text(
        "\n".join(json.dumps(r) for r in run_rows) + "\n", encoding="utf-8"
    )
    return run_dir


def test_ast_features_and_rci_exact() -> None:
    tasks = [
        Task(
            task_id="t1", dataset="humaneval_plus", task_type="function_writing",
            prompt="def f(x):\n    for i in x:\n        if i > 0: return i",
            description="```python\ndef f(x):\n    for i in x:\n        if i > 0: return i\n```",
            signature="def f(x):", examples="", sample_tests=["assert True"], tests=["assert True"],
        ),
        Task(
            task_id="t2", dataset="ds1000", task_type="data_science",
            prompt="broken python ( [ {", description="def bad(:", signature="", examples="",
            sample_tests=["assert True"], tests=["assert True"],
        ),
    ]
    feats = extract_ast_code_features(tasks)
    assert feats.shape[0] == 2
    assert np.isfinite(feats).all()
    # First task parsed AST with loop + branch
    assert feats[0, -11] == 1.0

    # Hand-checked RCI: task 0 picks m1 (q=0.5, c=2.0) dominated by m0 (q=1.0, c=1.0)
    q = np.array([[1.0, 0.5], [1.0, 1.0]])
    c = np.array([[1.0, 2.0], [1.0, 2.0]])
    rci_dom = compute_rci(q, c, [1, 0])
    assert rci_dom["rci_dominated_fraction"] == 0.5
    rci_opt = compute_rci(q, c, [0, 0])
    assert rci_opt["rci_dominated_fraction"] == 0.0


def test_pre_routers_end_to_end(tmp_path: Path) -> None:
    run_dir = _make_synthetic_run_dir(tmp_path)
    out_dir = tmp_path / "out_pre"
    summary, per_task = evaluate_week9_pre_routers(run_dir, "gpu", out_dir, use_minilm=False)
    cv = summary[summary["split"] == "cv"]
    assert set(cv["method"]) >= {
        "irt_router_g0", "flare_router_g0", "equirouter_g0", "cp_router_g0",
        "irt_router_g0.1", "flare_router_g0.1", "equirouter_g0.1", "cp_router_g0.1",
    }
    assert (cv["pass_rate"] >= 0.0).all() and (cv["pass_rate"] <= 1.0).all()
    assert len(per_task[per_task["split"] == "cv"]) == 30 * 8


def test_veridart_dart_agreement_and_cost_accounting(tmp_path: Path) -> None:
    ok, lit = _parse_crux_literal("ANSWER = [1,  2, 3]")
    assert ok and lit == "[1, 2, 3]"
    ast_ok, sig1, _, rep = _code_ast_sig("def f(x):\n    return x + 1\n")
    _, sig2, _, _ = _code_ast_sig("def f(x): return x+1")
    assert ast_ok and sig1 == sig2 and rep == 0.0

    run_dir = _make_synthetic_run_dir(tmp_path)
    out_dir = tmp_path / "out_vd"
    sum_df = evaluate_veridart(run_dir, "gpu", out_dir, run_dryrun=False, run_cruxi_ablation=True)
    cv = sum_df[sum_df["split"] == "cv"]
    assert any(cv["policy"].str.startswith("veridart_pure_"))
    assert any(cv["policy"].str.startswith("veridart_with_cruxi_inv_"))
    # Verify 2-draft cost accounting on raw draft table
    from pipeline.datasets import load_tasks
    from pipeline.run import load_runs
    tmap = {t.task_id: t for t in load_tasks(run_dir / "tasks.jsonl")}
    dft = build_draft_feature_table(load_runs(run_dir / "runs.jsonl"), tmap, run_dir)
    assert np.allclose(dft["partner_cost_usd"], dft["cost_usd"])
    crux_rows = dft[(dft["task_type"] == "code_reasoning") & (dft["model_id"] == "m_cheap")]
    # Even tasks agree across all 3 runs; odd tasks disagree between run_i and run_(i+1)
    assert crux_rows["dart_agree"].mean() < 1.0
    assert crux_rows["dart_agree"].mean() > 0.0
