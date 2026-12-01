"""Launch and monitor 15 parallel Week 9 Modal shards across Week 8 profiles."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


WEEK8_PROFILES = [
    "fazle",
    "apasijannn",
    "sittiaminahms",
    "berlianasrlta",
    "wtfisggng",
    "riset-kp",
    "yaraxoaraal",
]

SHARD_SPECS = [
    # (model_id, gpu, shard_index, num_shards)
    ("qwen3-8b-think", "L40S", 0, 4),
    ("qwen3-8b-think", "L40S", 1, 4),
    ("qwen3-8b-think", "L40S", 2, 4),
    ("qwen3-8b-think", "L40S", 3, 4),
    ("qwen3-4b-original-think", "A10", 0, 4),
    ("qwen3-4b-original-think", "A10", 1, 4),
    ("qwen3-4b-original-think", "A10", 2, 4),
    ("qwen3-4b-original-think", "A10", 3, 4),
    ("qwen3-1.7b-think", "A10", 0, 3),
    ("qwen3-1.7b-think", "A10", 1, 3),
    ("qwen3-1.7b-think", "A10", 2, 3),
    ("qwen3-8b", "A10", 0, 1),
    ("qwen3-4b", "A10", 0, 1),
    ("qwen3-4b-original", "A10", 0, 1),
    ("qwen3-1.7b", "A10", 0, 1),
]


def _shard_name(model_id: str, shard_idx: int, num_shards: int) -> str:
    return f"{model_id}__s{shard_idx}of{num_shards}"


def _expected_rows(n_tasks: int, shard_idx: int, num_shards: int, repeats: int = 3) -> int:
    count = sum(1 for i in range(n_tasks) if i % num_shards == shard_idx)
    return count * repeats


def _is_shard_done(shard_dir: Path, expected: int) -> bool:
    runs_path = shard_dir / "runs.jsonl"
    if not runs_path.is_file():
        return False
    lines = [ln for ln in runs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return len(lines) >= expected


def _ensure_deployed(profile: str, log_dir: Path) -> bool:
    env = {**os.environ, "MODAL_PROFILE": profile, "PYTHONIOENCODING": "utf-8"}
    check = subprocess.run(
        ["modal", "app", "list"],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check.returncode == 0 and "kp-llm-routing" in check.stdout and "deployed" in check.stdout:
        return True
    dep = subprocess.run(
        ["modal", "deploy", "pipeline/modal_batch.py"],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    (log_dir / f"deploy_{profile}.log").write_text(
        (dep.stdout or "") + "\n" + (dep.stderr or ""),
        encoding="utf-8",
    )
    return dep.returncode == 0


def _write_status(status_path: Path, status: dict) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, default=Path("runs/week9/pilot_200x3x7/tasks_new_150.jsonl"))
    parser.add_argument("--config", type=Path, default=Path("runs/week8/pilot_50x3x7/experiment.yaml"))
    parser.add_argument("--out-base", type=Path, default=Path("runs/week9/pilot_200x3x7"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--think-max-tokens", type=int, default=16384)
    parser.add_argument("--profiles", default=",".join(WEEK8_PROFILES))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    n_tasks = sum(1 for ln in args.tasks.read_text(encoding="utf-8").splitlines() if ln.strip())
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    log_dir = args.out_base / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.out_base / "launch_status.json"

    pending = []
    done_shards = []
    for model_id, gpu, idx, n_sh in SHARD_SPECS:
        name = _shard_name(model_id, idx, n_sh)
        sdir = args.out_base / "shards" / name
        exp = _expected_rows(n_tasks, idx, n_sh, args.repeats)
        if _is_shard_done(sdir, exp):
            done_shards.append(name)
        else:
            pending.append((model_id, gpu, idx, n_sh, name, sdir, exp))

    status = {
        "n_tasks": n_tasks,
        "profiles": profiles,
        "done": done_shards,
        "running": {},
        "failed": {},
        "queued": [item[4] for item in pending],
    }
    _write_status(status_path, status)
    print(f"Tasks={n_tasks}, done={len(done_shards)}, pending={len(pending)}, profiles={profiles}")

    if args.dry_run or not pending:
        return 0

    healthy_profiles = []
    for p in profiles:
        ok = _ensure_deployed(p, log_dir)
        print(f"Deploy check [{p}]: {'OK' if ok else 'FAIL'}")
        if ok:
            healthy_profiles.append(p)
        else:
            status["failed"][f"deploy:{p}"] = "modal deploy failed; see log"

    if len(healthy_profiles) < 2:
        _write_status(status_path, status)
        print("Fewer than 2 healthy Modal profiles available; aborting.", file=sys.stderr)
        return 2

    # Round-robin dispatch: max 2 concurrent shards per profile, max 1 L40S per profile
    active: list[tuple[subprocess.Popen, str, str, str, Path, int, object]] = []
    prof_counts: dict[str, int] = {p: 0 for p in healthy_profiles}
    prof_l40s: dict[str, int] = {p: 0 for p in healthy_profiles}
    bad_profiles: set[str] = set()
    queue = list(pending)
    rr_idx = 0

    def pick_profile(gpu: str) -> str | None:
        nonlocal rr_idx
        n = len(healthy_profiles)
        for off in range(n):
            p = healthy_profiles[(rr_idx + off) % n]
            if p in bad_profiles:
                continue
            if prof_counts[p] >= 2:
                continue
            if gpu == "L40S" and prof_l40s[p] >= 1:
                continue
            rr_idx = (rr_idx + off + 1) % n
            return p
        return None

    while queue or active:
        # Try launching queued shards
        still_waiting = []
        for item in queue:
            model_id, gpu, idx, n_sh, name, sdir, exp = item
            p = pick_profile(gpu)
            if p is None:
                still_waiting.append(item)
                continue
            sdir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"{name}.log"
            fh = log_file.open("w", encoding="utf-8")
            cmd = [
                sys.executable, "-m", "pipeline.cli", "pilot",
                "--tasks", str(args.tasks),
                "--models", model_id,
                "--per-type", "0",
                "--repeats", str(args.repeats),
                "--config", str(args.config),
                "--output", str(sdir),
                "--sandbox",
                "--skip-analysis",
                "--gpu", gpu,
                "--think-max-tokens", str(args.think_max_tokens),
                "--shard-index", str(idx),
                "--num-shards", str(n_sh),
            ]
            env = {**os.environ, "MODAL_PROFILE": p, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
            active.append((proc, name, p, gpu, sdir, exp, fh))
            prof_counts[p] += 1
            if gpu == "L40S":
                prof_l40s[p] += 1
            status["running"][name] = {"profile": p, "gpu": gpu, "pid": proc.pid}
            if name in status["queued"]:
                status["queued"].remove(name)
            print(f"Launched {name} ({gpu}) on profile={p} pid={proc.pid}", flush=True)

        queue = still_waiting
        _write_status(status_path, status)

        if not active:
            if queue:
                print("No healthy profiles left for remaining queue; stopping.", file=sys.stderr)
                break
            continue

        time.sleep(15)
        next_active = []
        for proc, name, p, gpu, sdir, exp, fh in active:
            rc = proc.poll()
            if rc is None:
                next_active.append((proc, name, p, gpu, sdir, exp, fh))
                continue
            fh.close()
            prof_counts[p] = max(0, prof_counts[p] - 1)
            if gpu == "L40S":
                prof_l40s[p] = max(0, prof_l40s[p] - 1)
            status["running"].pop(name, None)
            if rc == 0 and _is_shard_done(sdir, exp):
                status["done"].append(name)
                print(f"DONE {name} on {p}", flush=True)
            else:
                log_tail = (log_dir / f"{name}.log").read_text(encoding="utf-8", errors="replace")[-500:]
                status["failed"][name] = {"profile": p, "returncode": rc, "tail": log_tail}
                print(f"FAIL {name} on {p} rc={rc}", flush=True)
                if any(tok in log_tail.lower() for tok in ("quota", "billing", "spend limit", "credit", "unauthorized")):
                    bad_profiles.add(p)
                if len(bad_profiles) >= 3:
                    print("3+ profiles hit quota/billing errors; aborting remaining launches.", file=sys.stderr)
                    queue.clear()
            _write_status(status_path, status)
        active = next_active

    return 1 if status["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
