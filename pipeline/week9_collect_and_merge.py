"""Collect remaining spawned Modal shards sequentially (low local RAM) and merge 50+150 -> 200x3x7."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .datasets import load_tasks, save_tasks
from .week8_stage2 import evaluate_7opt_and_gate, merge_shards, truncation_and_token_report
from .week9_launch_modal import SHARD_SPECS, _expected_rows, _is_shard_done, _shard_name


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-base", type=Path, default=Path("runs/week9/pilot_200x3x7"))
    parser.add_argument("--tasks-new", type=Path, default=Path("runs/week9/pilot_200x3x7/tasks_new_150.jsonl"))
    parser.add_argument("--old50-dir", type=Path, default=Path("runs/week8/pilot_50x3x7"))
    parser.add_argument("--config", type=Path, default=Path("runs/week8/pilot_50x3x7/experiment.yaml"))
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    status_path = args.out_base / "launch_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    n_tasks = sum(1 for ln in args.tasks_new.read_text(encoding="utf-8").splitlines() if ln.strip())

    # Map shard -> profile from status or profile.txt
    prof_map: dict[str, str] = {}
    for k, v in status.get("running", {}).items():
        prof_map[k] = v["profile"]
    for k, v in status.get("failed", {}).items():
        if isinstance(v, dict) and "profile" in v:
            prof_map[k] = v["profile"]

    shard_dirs: list[Path] = []
    for model_id, gpu, idx, n_sh in SHARD_SPECS:
        name = _shard_name(model_id, idx, n_sh)
        sdir = args.out_base / "shards" / name
        shard_dirs.append(sdir)
        exp = _expected_rows(n_tasks, idx, n_sh, 3)
        if _is_shard_done(sdir, exp):
            print(f"OK (already done): {name}")
            continue
        pfile = sdir / "profile.txt"
        profile = pfile.read_text(encoding="utf-8").strip() if pfile.is_file() else prof_map.get(name, "")
        if not profile:
            print(f"Missing profile for {name}; skipping.", file=sys.stderr)
            continue
        print(f"Collecting {name} on profile={profile}...", flush=True)
        env = {**os.environ, "MODAL_PROFILE": profile, "PYTHONIOENCODING": "utf-8"}
        cmd = [
            sys.executable, "-m", "pipeline.cli", "pilot",
            "--tasks", str(args.tasks_new),
            "--models", model_id,
            "--per-type", "0",
            "--repeats", "3",
            "--config", str(args.config),
            "--output", str(sdir),
            "--sandbox",
            "--skip-analysis",
            "--gpu", gpu,
            "--shard-index", str(idx),
            "--num-shards", str(n_sh),
        ]
        res = subprocess.run(cmd, env=env)
        if res.returncode != 0 or not _is_shard_done(sdir, exp):
            print(f"Shard {name} incomplete (rc={res.returncode}).", file=sys.stderr)
            return 1

    # Merge 150 new shards + old 50-task directory into unified 200x3x7
    all_tasks = load_tasks(args.old50_dir / "tasks.jsonl") + load_tasks(args.tasks_new)
    save_tasks(args.out_base / "tasks.jsonl", all_tasks)
    merge_shards(args.out_base, [args.old50_dir, *shard_dirs])
    tbl = truncation_and_token_report(args.out_base)
    tbl.to_csv(args.out_base / "stage2_model_by_type.csv", index=False)
    print(f"Merged 200x3x7 into {args.out_base} ({len(all_tasks)} tasks)")
    print(tbl[tbl["task_type"] == "ALL"].round(4).to_string(index=False))

    if not args.skip_eval:
        gate = evaluate_7opt_and_gate(args.out_base)
        print(gate.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
