"""Prepare 150 new disjoint stratified tasks for Week 9 200x3x7 thinking grid."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from .datasets import dedup_tasks, load_tasks, save_tasks
from .evaluate import task_groups
from .schema import Task


def prepare_new_150(
    main_tasks_path: Path = Path("runs/kurnia_modal/main/tasks.jsonl"),
    old50_tasks_path: Path = Path("runs/week8/pilot_50x3x7/tasks.jsonl"),
    out_path: Path = Path("runs/week9/pilot_200x3x7/tasks_new_150.jsonl"),
    per_type: int = 30,
    seed: int = 42,
) -> list[Task]:
    main_tasks, _ = dedup_tasks(load_tasks(main_tasks_path))
    old50_tasks = load_tasks(old50_tasks_path)

    old_ids = {t.task_id for t in old50_tasks}
    old_df = pd.DataFrame([t.to_dict() for t in old50_tasks])
    old_groups = set(task_groups(old_df).astype(str))

    main_df = pd.DataFrame([t.to_dict() for t in main_tasks])
    main_groups = task_groups(main_df).astype(str).tolist()

    eligible: list[Task] = [
        t
        for t, grp in zip(main_tasks, main_groups)
        if t.task_id not in old_ids and grp not in old_groups
    ]

    rng = random.Random(seed)
    picked: list[Task] = []
    for tt in sorted({t.task_type for t in eligible}):
        pool = [t for t in eligible if t.task_type == tt]
        by_ds: dict[str, list[Task]] = {}
        for t in pool:
            by_ds.setdefault(t.dataset, []).append(t)
        for ds_list in by_ds.values():
            rng.shuffle(ds_list)

        total_ds = len(pool)
        ds_names = sorted(by_ds)
        # Largest-remainder proportional allocation across datasets within task_type
        raw_alloc = {ds: (per_type * len(by_ds[ds]) / total_ds) for ds in ds_names}
        counts = {ds: min(int(raw_alloc[ds]), len(by_ds[ds])) for ds in ds_names}
        rem = per_type - sum(counts.values())
        for ds in sorted(ds_names, key=lambda d: raw_alloc[d] - counts[d], reverse=True):
            if rem <= 0:
                break
            if counts[ds] < len(by_ds[ds]):
                counts[ds] += 1
                rem -= 1
        for ds in ds_names:
            picked.extend(by_ds[ds][: counts[ds]])

    # Verify zero overlap by task_id and source group
    picked_ids = {t.task_id for t in picked}
    picked_df = pd.DataFrame([t.to_dict() for t in picked])
    picked_groups = set(task_groups(picked_df).astype(str))
    assert not (picked_ids & old_ids), "task_id overlap with old50"
    assert not (picked_groups & old_groups), "group overlap with old50"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_tasks(out_path, picked)

    summary = picked_df.groupby(["task_type", "dataset"]).size()
    print(f"Prepared {len(picked)} new disjoint tasks -> {out_path}")
    print(summary.to_string())
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", type=Path, default=Path("runs/kurnia_modal/main/tasks.jsonl"))
    parser.add_argument("--old50", type=Path, default=Path("runs/week8/pilot_50x3x7/tasks.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("runs/week9/pilot_200x3x7/tasks_new_150.jsonl"))
    parser.add_argument("--per-type", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_new_150(args.main, args.old50, args.out, args.per_type, args.seed)


if __name__ == "__main__":
    main()
