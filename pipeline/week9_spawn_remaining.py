"""Lightweight spawner for any Modal shards that failed local Python startup due to paging limit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from .modal_batch import APP_NAME, THINKING, THINK_MAX_TOKENS
from .prompts import render_prompt
from .schema import Task


def _load_tasks_light(path: Path) -> list[Task]:
    tasks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            tasks.append(Task.from_dict(json.loads(line)))
    return tasks


def _spawn_one(tasks_path: Path, sdir: Path, model_id: str, gpu: str, shard_idx: int, num_shards: int) -> None:
    import modal

    all_tasks = _load_tasks_light(tasks_path)
    shard_tasks = [t for i, t in enumerate(all_tasks) if i % num_shards == shard_idx]
    prompts = [render_prompt(t) for t in shard_tasks]
    signature = hashlib.sha256("\n".join(prompts).encode("utf-8")).hexdigest()[:16]
    calls_path = sdir / "calls.json"
    saved = json.loads(calls_path.read_text(encoding="utf-8")) if calls_path.is_file() else {}
    if saved.get("signature") != signature:
        saved = {"signature": signature, "calls": {}}
    if model_id in saved["calls"]:
        print(f"Already spawned {model_id} in {sdir}: {saved['calls'][model_id]}")
        return

    fn_name = "generate_batch_l40s" if gpu == "L40S" else "generate_batch"
    fn = modal.Function.from_name(APP_NAME, fn_name)
    limit = THINK_MAX_TOKENS if model_id in THINKING else 8192
    call = fn.spawn(model_id, prompts, 3, limit, 42)
    saved["calls"][model_id] = call.object_id
    sdir.mkdir(parents=True, exist_ok=True)
    calls_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    print(f"Spawned {sdir.name}: {call.object_id} ({len(prompts)} tasks, {gpu})")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-base", type=Path, default=Path("runs/week9/pilot_200x3x7"))
    parser.add_argument("--tasks", type=Path, default=Path("runs/week9/pilot_200x3x7/tasks_new_150.jsonl"))
    parser.add_argument("--one", default=None, help="Internal: shard_name|profile|gpu")
    args = parser.parse_args()

    if args.one:
        name, _, gpu = args.one.split("|")
        model_id, shard_part = name.split("__s")
        idx_s, n_s = shard_part.split("of")
        _spawn_one(args.tasks, args.out_base / "shards" / name, model_id, gpu, int(idx_s), int(n_s))
        return 0

    status_path = args.out_base / "launch_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    failed = status.get("failed", {})
    if not failed:
        print("No failed shards to respawn.")
        return 0

    for name, info in failed.items():
        if name.startswith("deploy:"):
            continue
        profile = info["profile"]
        gpu = "L40S" if "8b-think" in name else "A10"
        env = {**os.environ, "MODAL_PROFILE": profile, "PYTHONIOENCODING": "utf-8"}
        res = subprocess.run(
            [sys.executable, "-m", "pipeline.week9_spawn_remaining", "--one", f"{name}|{profile}|{gpu}"],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        print(f"[{profile}] {name} -> rc={res.returncode} {res.stdout.strip()} {res.stderr.strip()[:200]}")
        (args.out_base / "shards" / name / "profile.txt").write_text(profile, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
