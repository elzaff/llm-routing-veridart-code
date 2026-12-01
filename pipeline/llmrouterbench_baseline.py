"""Local adapter for LLMRouterBench Avengers-Pro's simple cluster router.

Run after a Modal pilot: python -m pipeline.llmrouterbench_baseline runs/kurnia_modal/main
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from .datasets import load_tasks
from .evaluate import assign_folds
from .extra_experiments import api_price
from .prompts import render_prompt


def run(run_dir: Path) -> tuple[Path, Path]:
    tasks = load_tasks(run_dir / "tasks.jsonl")
    meta = pd.DataFrame(
        [
            {
                "task_id": task.task_id,
                "dataset": task.dataset,
                "task_type": task.task_type,
                "metadata": task.metadata,
                "prompt": render_prompt(task),
            }
            for task in tasks
        ]
    )
    folded = assign_folds(meta, n_splits=5, seed=42).set_index("task_id")
    runs = pd.read_json(run_dir / "runs.jsonl", lines=True)
    prices = runs["model_id"].map(api_price)
    runs["api_cost_usd"] = (
        runs["prompt_tokens"] * prices.str[0] + runs["output_tokens"] * prices.str[1]
    ) / 1_000_000
    per_task = (
        runs.groupby(["task_id", "model_id"])
        .agg(
            pass_rate=("full_tests_ok", "mean"),
            api_cost_usd=("api_cost_usd", "mean"),
        )
        .reset_index()
    )
    quality = per_task.pivot(index="task_id", columns="model_id", values="pass_rate")
    cost = per_task.pivot(index="task_id", columns="model_id", values="api_cost_usd")
    model_ids = list(quality.columns)
    task_ids = list(folded.index)
    texts = meta.set_index("task_id").loc[task_ids, "prompt"]
    records: list[dict] = []
    for fold in sorted(folded["fold"].unique()):
        train_ids = folded.index[folded["fold"] != fold]
        test_ids = folded.index[folded["fold"] == fold]
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), max_features=5000, sublinear_tf=True,
            strip_accents="unicode",
        )
        x_train = vectorizer.fit_transform(texts.loc[train_ids])
        x_test = vectorizer.transform(texts.loc[test_ids])
        kmeans = KMeans(n_clusters=25, random_state=42, n_init=10).fit(x_train)
        train_clusters = pd.Series(kmeans.labels_, index=train_ids)
        test_clusters = kmeans.predict(x_test)
        choices: dict[str, dict[str, str]] = {"avengerspro_quality": {}, "avengerspro_balance": {}}
        for cluster in sorted(train_clusters.unique()):
            members = train_clusters.index[train_clusters == cluster]
            q = quality.loc[members].mean()
            c = cost.loc[members].mean()
            choices["avengerspro_quality"][str(cluster)] = min(
                model_ids, key=lambda model: (-q[model], c[model], model)
            )
            q_range = q.max() - q.min()
            normalized_q = (q - q.min()) / q_range if q_range else q * 0 + 1
            max_cost = c.max()
            normalized_cost = 1 - c / max_cost if max_cost else c * 0 + 1
            score = 0.7 * normalized_q + 0.3 * normalized_cost
            choices["avengerspro_balance"][str(cluster)] = min(
                model_ids, key=lambda model: (-score[model], c[model], model)
            )
        for task_id, cluster in zip(test_ids, test_clusters):
            for policy, by_cluster in choices.items():
                model = by_cluster[str(cluster)]
                observed = per_task[
                    (per_task["task_id"] == task_id) & (per_task["model_id"] == model)
                ].iloc[0]
                records.append(
                    {
                        "task_id": task_id,
                        "fold": int(fold),
                        "policy": policy,
                        "cluster": int(cluster),
                        "model_id": model,
                        "pass_rate": float(observed["pass_rate"]),
                        "api_cost_usd": float(observed["api_cost_usd"]),
                    }
                )
    predictions = pd.DataFrame(records)
    assert len(predictions) == 2 * len(tasks) and predictions["pass_rate"].notna().all()
    rng = np.random.default_rng(42)
    summary = []
    for policy, group in predictions.groupby("policy"):
        row = {"policy": policy, "tasks": len(group)}
        for column in ("pass_rate", "api_cost_usd"):
            values = group[column].to_numpy()
            means = values[rng.integers(0, len(values), size=(1000, len(values)))].mean(axis=1)
            row[column] = float(values.mean())
            row[f"{column}_ci_low"], row[f"{column}_ci_high"] = map(
                float, np.quantile(means, [0.025, 0.975])
            )
        summary.append(row)
    per_task_path = run_dir / "llmrouterbench_baseline_per_task.csv"
    summary_path = run_dir / "llmrouterbench_baseline_summary.csv"
    predictions.to_csv(per_task_path, index=False)
    pd.DataFrame(summary).to_csv(summary_path, index=False)
    return per_task_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    paths = run(args.run_dir)
    print(pd.read_csv(paths[1]).round(6).to_string(index=False))


if __name__ == "__main__":
    main()
