"""Small offline benchmark replay engine for cost-aware LLM routing."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Iterable, Mapping

import pandas as pd


METHODS = {
    "cheapest": "Always cheapest",
    "best_single": "Best single model",
    "adaptive": "Adaptive (TF-IDF + Ridge)",
    "oracle": "Oracle (upper bound only)",
}

_REQUIRED = {"query_id", "query", "model", "score", "split"}
_VALID_METHODS = set(METHODS)


def _frame(records: Any) -> pd.DataFrame:
    frame = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    missing = _REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"records missing required columns: {', '.join(sorted(missing))}")
    frame = frame.copy()
    frame["model"] = frame["model"].astype("string").str.strip()
    frame["query"] = frame["query"].fillna("").astype(str)
    frame["score"] = pd.to_numeric(frame["score"], errors="coerce")
    frame.loc[~frame["score"].map(lambda value: pd.notna(value) and math.isfinite(float(value))), "score"] = float("nan")
    frame = frame[frame["model"].notna() & frame["model"].ne("") & frame["score"].notna()]
    if frame.empty:
        raise ValueError("records must contain at least one row with a model and numeric score")
    return frame


def _costs(frame: pd.DataFrame, costs: Mapping[str, float] | None) -> dict[str, float]:
    result: dict[str, float] = {}
    supplied = costs or {}
    for model in sorted(frame["model"].unique().tolist()):
        value = supplied.get(model)
        if model in supplied and value is not None:
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"cost for {model!r} must be a non-negative number") from exc
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"cost for {model!r} must be a non-negative finite number")
            result[model] = number
            continue
        if "cost" in frame.columns:
            vals = pd.to_numeric(frame.loc[frame["model"] == model, "cost"], errors="coerce")
            vals = vals[vals.map(lambda val: pd.notna(val) and math.isfinite(float(val)) and val >= 0)]
            if not vals.empty:
                result[model] = float(vals.mean())
                continue
        result[model] = 1.0
    return result


def _train_rows(frame: pd.DataFrame, train_split: str) -> pd.DataFrame:
    train = frame[frame["split"].astype(str) == str(train_split)]
    if train.empty:
        raise ValueError(f"no training rows found for split={train_split!r}")
    return train


def _means(train: pd.DataFrame) -> dict[str, float]:
    return train.groupby("model")["score"].mean().astype(float).to_dict()


def _adaptive_scores_many(queries: list[str], train: pd.DataFrame, means: dict[str, float]) -> list[dict[str, float]]:
    """Fit once for benchmark replay; use per-model means when data is too small."""
    fallback = [means.copy() for _ in queries]
    if not queries:
        return fallback
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import Ridge

        texts = train["query"].astype(str).tolist()
        vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        x_train = vectorizer.fit_transform(texts)
        x_queries = vectorizer.transform([str(query) for query in queries])
        if x_train.shape[1] == 0:
            return fallback
        predictions = [means.copy() for _ in queries]
        for model in means:
            rows = train[train["model"] == model]
            if len(rows) < 2:
                continue
            model_x = vectorizer.transform(rows["query"].astype(str).tolist())
            regressor = Ridge(alpha=1.0)
            regressor.fit(model_x, rows["score"].astype(float).to_numpy())
            model_predictions = regressor.predict(x_queries)
            for index, score in enumerate(model_predictions):
                predictions[index][model] = max(0.0, min(1.0, float(score)))
        return predictions
    except (ImportError, ValueError, TypeError):
        return fallback


def _adaptive_scores(query: str, train: pd.DataFrame, means: dict[str, float]) -> dict[str, float]:
    return _adaptive_scores_many([query], train, means)[0]


def _pick(scores: Mapping[str, float], costs: Mapping[str, float], threshold: float) -> str:
    eligible = [model for model, score in scores.items() if score >= threshold]
    if eligible:
        return min(eligible, key=lambda model: (costs.get(model, 1.0), -scores[model], model))
    return min(scores, key=lambda model: (-scores[model], costs.get(model, 1.0), model))


def route_query(
    query: str,
    records: Any,
    method: str,
    costs: Mapping[str, float] | None,
    threshold: float,
    train_split: str = "train",
) -> dict[str, Any]:
    """Choose one model using training-only signals, except for evaluation-only oracle."""
    if method not in _VALID_METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {', '.join(sorted(_VALID_METHODS))}")
    try:
        threshold = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold must be numeric") from exc
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")

    frame = _frame(records)
    if method == "oracle":
        matching = frame[(frame["split"].astype(str) != str(train_split)) & (frame["query"] == str(query))]
        if matching.empty:
            raise ValueError("oracle requires matching held-out query rows; use only for evaluation")
        scores = matching.groupby("model")["score"].mean().astype(float).to_dict()
        chosen = _pick(scores, _costs(matching, costs), threshold)
        return {
            "selected_model": chosen,
            "predicted_scores": scores,
            "reason": "Oracle upper bound: uses held-out measured scores; not deployable.",
            "method": method,
        }

    train = _train_rows(frame, train_split)
    model_costs = _costs(train, costs)
    means = _means(train)
    available_costs = {model: model_costs.get(model, 1.0) for model in means}
    if method == "cheapest":
        chosen = min(means, key=lambda model: (available_costs[model], model))
        scores = means
        reason = f"Always-cheapest baseline selected {chosen} (estimated cost {available_costs[chosen]:g})."
    elif method == "best_single":
        chosen = min(means, key=lambda model: (-means[model], available_costs[model], model))
        scores = means
        reason = f"Best-single baseline selected {chosen} (training mean score {means[chosen]:g})."
    else:
        scores = _adaptive_scores(str(query), train, means)
        chosen = _pick(scores, available_costs, threshold)
        if any(score >= threshold for score in scores.values()):
            reason = f"Lowest-cost model meeting score threshold: {chosen}."
        else:
            reason = f"No model met threshold; selected highest predicted score, with cost tie-break: {chosen}."
    return {
        "selected_model": chosen,
        "predicted_scores": {model: float(score) for model, score in scores.items()},
        "reason": reason,
        "method": method,
    }


def evaluate_benchmark(
    records: Any,
    costs: Mapping[str, float] | None,
    threshold: float,
    methods: Iterable[str] | None = None,
    test_split: str = "test",
) -> pd.DataFrame:
    """Replay methods on held-out query groups and return aggregate benchmark metrics."""
    frame = _frame(records)
    try:
        threshold = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold must be numeric") from exc
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    train = _train_rows(frame, "train")
    test = frame[frame["split"].astype(str) == str(test_split)]
    selected_methods = list(methods) if methods is not None else ["cheapest", "best_single", "adaptive", "oracle"]
    invalid = set(selected_methods) - _VALID_METHODS
    if invalid:
        raise ValueError(f"unknown methods: {', '.join(sorted(invalid))}")
    if not selected_methods:
        raise ValueError("methods must contain at least one routing method")

    configured_costs = _costs(train, costs)
    groups = []
    train_models = set(train["model"].tolist())
    for _, group in test.groupby("query_id", sort=False):
        if train_models.issubset(set(group["model"].tolist())):
            groups.append(group[group["model"].isin(train_models)])
    group_queries = [str(group["query"].iloc[0]) for group in groups]
    adaptive_predictions = _adaptive_scores_many(group_queries, train, _means(train)) if "adaptive" in selected_methods else []

    choices: dict[str, list[tuple[float, float, str]]] = {method: [] for method in selected_methods}
    for group_index, group in enumerate(groups):
        query = str(group["query"].iloc[0])
        # Compare policies on complete query groups so each selection has measured quality.
        candidate_frame = pd.concat([train, group], ignore_index=True)
        test_by_model = group.groupby("model", sort=False).agg(score=("score", "mean"))
        test_costs: dict[str, float] = {}
        for model in train_models:
            model_rows = group[group["model"] == model]
            if "cost" in model_rows.columns:
                values = pd.to_numeric(model_rows["cost"], errors="coerce")
                values = values[values.map(lambda val: pd.notna(val) and math.isfinite(float(val)) and val >= 0)]
                if not values.empty:
                    test_costs[model] = float(values.mean())
                    continue
            test_costs[model] = configured_costs.get(model, 1.0)

        for method in selected_methods:
            if method == "oracle":
                predicted = test_by_model["score"].astype(float).to_dict()
                selected = _pick(predicted, test_costs, float(threshold))
            elif method == "adaptive":
                predicted = adaptive_predictions[group_index]
                selected = _pick(predicted, configured_costs, float(threshold))
            else:
                result = route_query(query, candidate_frame, method, costs, threshold)
                selected = result["selected_model"]
            if selected not in test_by_model.index:
                continue
            choices[method].append((float(test_by_model.loc[selected, "score"]), test_costs[selected], selected))

    best_single_choices = choices.get("best_single", [])
    baseline_score = sum(row[0] for row in best_single_choices) / len(best_single_choices) if best_single_choices else math.nan
    baseline_cost = sum(row[1] for row in best_single_choices) if best_single_choices else math.nan
    results = []
    for method in selected_methods:
        rows = choices[method]
        mean_score = sum(row[0] for row in rows) / len(rows) if rows else math.nan
        total_cost = sum(row[1] for row in rows) if rows else math.nan
        mean_cost = total_cost / len(rows) if rows else math.nan
        cost_savings = (1 - total_cost / baseline_cost) * 100 if rows and baseline_cost > 0 else (0.0 if rows and baseline_cost == 0 else math.nan)
        quality_retention = mean_score / baseline_score * 100 if rows and baseline_score != 0 else (100.0 if rows and mean_score == 0 else math.nan)
        results.append({
            "method": method,
            "mean_score": mean_score,
            "total_cost": total_cost,
            "cost_savings_pct": cost_savings,
            "quality_retention_pct": quality_retention,
            "selected_model_counts": dict(Counter(row[2] for row in rows)),
        })
    return pd.DataFrame(results, columns=[
        "method", "mean_score", "total_cost", "cost_savings_pct", "quality_retention_pct", "selected_model_counts"
    ])
