"""kNN router with shrinkage and an execution verifier.

The router is deliberately interpretable: it predicts pass rate and cost from
similar training tasks, shrinks toward a task-type prior when evidence is thin,
and only calls a stronger model when the cheap candidate is below tau.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics.pairwise import cosine_similarity

from .backends import GenerationResult, ModelBackend
from .cost import compute_cost
from .execution import evaluate_candidate
from .prompts import estimate_tokens, render_prompt
from .schema import ExecutionResult, ModelSpec, Prediction, Task


class Embedder(Protocol):
    def fit_transform(self, texts: list[str]) -> np.ndarray: ...

    def transform(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    def __init__(self, max_features: int = 20000) -> None:
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=max_features,
            sublinear_tf=True,
            strip_accents="unicode",
        )

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.fit_transform(texts).toarray()

    def transform(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray()


class HashingEmbedder:
    def __init__(self, n_features: int = 2**18) -> None:
        self.vectorizer = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
        )

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray()

    def transform(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray()


class SentenceTransformerEmbedder:
    """Optional embedder; requires sentence-transformers only if selected.

    Models and vectors are shared per process: cross-validation refits the
    router many times on the same prompts, and each refit would re-encode them.
    """

    _models: dict[str, object] = {}
    _vectors: dict[str, dict[str, np.ndarray]] = {}

    def __init__(
        self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ) -> None:
        # Keep transformers from importing TensorFlow, which this path never uses.
        os.environ.setdefault("USE_TF", "0")
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        if model_name not in self._models:
            self._models[model_name] = SentenceTransformer(model_name)
        self.model = self._models[model_name]
        # E5 models expect a task prefix; "query:" suits symmetric similarity.
        self.prefix = "query: " if "e5" in model_name.lower() else ""

    def transform(self, texts: list[str]) -> np.ndarray:
        cache = self._vectors.setdefault(self.model_name, {})
        missing = [text for text in dict.fromkeys(texts) if text not in cache]
        if missing:
            encoded = self.model.encode(
                [self.prefix + text for text in missing],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            cache.update(zip(missing, encoded))
        return np.stack([cache[text] for text in texts])

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        return self.transform(texts)


def build_embedder(name: str = "tfidf", **kwargs) -> Embedder:
    lowered = name.lower()
    if lowered == "tfidf":
        return TfidfEmbedder(**kwargs)
    if lowered == "hashing":
        return HashingEmbedder(**kwargs)
    if lowered in {"sentence-transformer", "sentence_transformer", "st"}:
        return SentenceTransformerEmbedder(**kwargs)
    if lowered.startswith("st:"):
        return SentenceTransformerEmbedder(name[3:], **kwargs)
    raise ValueError(f"unknown embedder: {name}")


@dataclass
class RoutingTable:
    task_ids: list[str]
    prompts: list[str]
    task_types: list[str]
    datasets: list[str]
    model_ids: list[str]
    quality: np.ndarray
    cost: np.ndarray
    latency: np.ndarray
    embeddings: np.ndarray
    embedder: Embedder
    # Mean token counts per task x model; NaN when the aggregate lacks them.
    output_tokens: np.ndarray | None = None
    reasoning_tokens: np.ndarray | None = None
    prompt_tokens: np.ndarray | None = None

    @classmethod
    def from_dataframe(
        cls,
        frame: pd.DataFrame,
        embedder: Embedder | None = None,
    ) -> "RoutingTable":
        required = {
            "task_id",
            "dataset",
            "task_type",
            "prompt",
            "model_id",
            "pass_rate",
            "mean_cost",
        }
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"missing columns for routing table: {sorted(missing)}")
        if frame.empty:
            raise ValueError("cannot build a routing table from an empty frame")
        embedder = embedder or TfidfEmbedder()
        model_ids = sorted(str(value) for value in frame["model_id"].unique())
        quality = frame.pivot_table(
            index="task_id", columns="model_id", values="pass_rate", aggfunc="mean"
        )
        cost = frame.pivot_table(
            index="task_id", columns="model_id", values="mean_cost", aggfunc="mean"
        )
        if "mean_latency_ms" in frame.columns:
            latency = frame.pivot_table(
                index="task_id",
                columns="model_id",
                values="mean_latency_ms",
                aggfunc="mean",
            )
        else:
            latency = pd.DataFrame(0.0, index=quality.index, columns=quality.columns)
        meta = frame.groupby("task_id").agg(
            prompt=("prompt", "first"),
            task_type=("task_type", "first"),
            dataset=("dataset", "first"),
        )
        task_ids = [str(value) for value in meta.index]
        quality = quality.reindex(index=task_ids, columns=model_ids)
        cost = cost.reindex(index=task_ids, columns=model_ids)
        latency = latency.reindex(index=task_ids, columns=model_ids)
        prompts = [str(value) for value in meta["prompt"].tolist()]
        embeddings = embedder.fit_transform(prompts)

        def matrix(column: str) -> np.ndarray:
            if column not in frame.columns:
                return np.full((len(task_ids), len(model_ids)), np.nan)
            return (
                frame.pivot_table(
                    index="task_id", columns="model_id", values=column, aggfunc="mean"
                )
                .reindex(index=task_ids, columns=model_ids)
                .to_numpy(dtype=float)
            )

        return cls(
            task_ids=task_ids,
            prompts=prompts,
            task_types=[str(value) for value in meta["task_type"].tolist()],
            datasets=[str(value) for value in meta["dataset"].tolist()],
            model_ids=model_ids,
            quality=quality.to_numpy(dtype=float),
            cost=cost.to_numpy(dtype=float),
            latency=latency.to_numpy(dtype=float),
            embeddings=embeddings,
            embedder=embedder,
            output_tokens=matrix("mean_output_tokens"),
            reasoning_tokens=matrix("mean_reasoning_tokens"),
            prompt_tokens=matrix("mean_prompt_tokens"),
        )


@dataclass
class RoutingDecision:
    selected: Prediction | None
    predictions: list[Prediction]
    reason: str
    ambiguous: bool = False


class KNNRouter:
    def __init__(
        self,
        table: RoutingTable,
        k: int = 5,
        kappa: float = 4.0,
        tau: float = 0.75,
        margin: float = 0.05,
        render_query: bool = True,
        lam: float | None = None,
        models: list[ModelSpec] | None = None,
        trust_task_type: bool = True,
        quality_model: str = "knn",
        cache_queries: bool = False,
    ) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        if kappa < 0:
            raise ValueError("kappa must be >= 0")
        self.table = table
        self.k = k
        self.kappa = kappa
        self.tau = tau
        self.margin = margin
        # False only for the raw-prompt ablation; the table must then hold raw prompts too.
        self.render_query = render_query
        # None: threshold rule (cheapest with p_hat >= tau). Set: trade-off rule,
        # maximise p_hat - lam * cost, with lam in pass-rate per USD.
        self.lam = lam
        # With model specs, cost = price x (known prompt tokens, neighbour-predicted
        # output/reasoning tokens) instead of the neighbours' mean cost.
        self.models = {model.model_id: model for model in models or []}
        self.prompt_token_ratio = self._prompt_token_ratio(table)
        # Step 1: a light classifier guesses the task-type distribution; its
        # probabilities mix the task-type priors. With trust_task_type a given
        # task_type is used as-is (service callers who know the workflow step);
        # evaluation sets it False so the router never sees the true label.
        self.trust_task_type = trust_task_type
        self.type_classifier: LogisticRegression | None = None
        if len(set(table.task_types)) >= 2:
            self.type_classifier = LogisticRegression(max_iter=1000)
            self.type_classifier.fit(table.embeddings, table.task_types)
        self.quality_regressor: RidgeCV | None = None
        if quality_model == "ridge":
            means = np.nan_to_num(np.nanmean(table.quality, axis=0))
            targets = np.where(np.isfinite(table.quality), table.quality, means)
            self.quality_regressor = RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0))
            self.quality_regressor.fit(table.embeddings, targets)
        self.prior_quality = self._prior(
            table.quality, table.task_types, table.model_ids
        )
        self.prior_cost = self._prior(table.cost, table.task_types, table.model_ids)
        self.prior_latency = self._prior(
            table.latency, table.task_types, table.model_ids
        )
        self.global_quality = np.nanmean(table.quality, axis=0)
        self.global_cost = np.nanmean(table.cost, axis=0)
        self.global_latency = np.nanmean(table.latency, axis=0)
        emb = np.asarray(table.embeddings, dtype=np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._normed_embeddings = emb / norms
        self._query_cache: dict[tuple[str, str, str], tuple] | None = (
            {} if cache_queries else None
        )

    @staticmethod
    def _prior(
        values: np.ndarray, task_types: list[str], model_ids: list[str]
    ) -> pd.DataFrame:
        frame = pd.DataFrame(values, columns=model_ids)
        frame["task_type"] = task_types
        return frame.groupby("task_type").mean(numeric_only=True)

    @staticmethod
    def _prompt_token_ratio(table: RoutingTable) -> np.ndarray:
        # Per-model tokenizer factor: billed prompt tokens / cheap char estimate.
        ratios = np.ones(len(table.model_ids))
        if table.prompt_tokens is None:
            return ratios
        estimate = np.array([estimate_tokens(p) for p in table.prompts], dtype=float)
        for index in range(len(table.model_ids)):
            values = table.prompt_tokens[:, index] / np.maximum(estimate, 1.0)
            values = values[np.isfinite(values) & (values > 0)]
            if values.size:
                ratios[index] = float(np.median(values))
        return ratios

    def task_type_weights(self, task: Task, query: np.ndarray) -> dict[str, float]:
        known = set(self.prior_quality.index)
        if self.trust_task_type and task.task_type in known:
            return {task.task_type: 1.0}
        if self.type_classifier is not None:
            probs = self.type_classifier.predict_proba(query)[0]
            return {
                str(label): float(prob)
                for label, prob in zip(self.type_classifier.classes_, probs)
            }
        if len(known) == 1:
            return {next(iter(known)): 1.0}
        return {}

    def _mixed_prior(
        self,
        prior: pd.DataFrame,
        global_values: np.ndarray,
        weights: dict[str, float],
        model_index: int,
    ) -> float:
        if not weights:
            value = global_values[model_index]
            return float(value) if np.isfinite(value) else 0.0
        return sum(
            weight * self._prior_value(prior, global_values, task_type, model_index)
            for task_type, weight in weights.items()
        )

    def _prior_value(
        self,
        prior: pd.DataFrame,
        global_values: np.ndarray,
        task_type: str,
        model_index: int,
    ) -> float:
        if task_type in prior.index:
            value = prior.iloc[list(prior.index).index(task_type), model_index]
            if np.isfinite(value):
                return float(value)
        value = global_values[model_index]
        return float(value) if np.isfinite(value) else 0.0

    def predict(
        self,
        task: Task,
        allowed_models: list[str] | None = None,
        max_cost: float | None = None,
        max_latency_ms: float | None = None,
    ) -> RoutingDecision:
        # Same template the table was built from, so neighbours match on content, not format.
        text = render_prompt(task) if self.render_query else task.prompt
        cache_key = (task.task_id, task.task_type, text)
        cached = self._query_cache.get(cache_key) if self._query_cache is not None else None
        if cached is None:
            query = self.table.embedder.transform([text])
            type_weights = self.task_type_weights(task, query)
            guessed_type = max(type_weights, key=type_weights.get) if type_weights else ""
            learned = (
                self.quality_regressor.predict(query)[0]
                if self.quality_regressor is not None
                else None
            )
            q_vec = np.asarray(query[0], dtype=np.float32)
            q_norm = float(np.linalg.norm(q_vec))
            similarities = (
                (self._normed_embeddings @ (q_vec / q_norm)).astype(float)
                if q_norm > 0
                else np.zeros(len(self.table.task_ids), dtype=float)
            )
            for index, task_id in enumerate(self.table.task_ids):
                if task_id == task.task_id:
                    similarities[index] = -1.0
            order = np.argsort(-similarities)
            cached = query, type_weights, guessed_type, learned, similarities, order
            if self._query_cache is not None:
                if len(self._query_cache) >= 1024:
                    self._query_cache.pop(next(iter(self._query_cache)))
                self._query_cache[cache_key] = cached
        query, type_weights, guessed_type, learned, similarities, order = cached
        query_tokens = float(estimate_tokens(text))
        neighbour_indices = [int(i) for i in order if similarities[i] > 0][: self.k]
        neighbour_sims = np.array(
            [similarities[i] for i in neighbour_indices], dtype=float
        )
        # Evidence mass: each neighbour counts in proportion to its similarity and the
        # task-type prior counts as kappa pseudo-neighbours. Close neighbours outweigh
        # the prior; distant ones barely move it.
        mass = float(neighbour_sims.sum()) if neighbour_sims.size else 0.0
        weight = mass / (mass + self.kappa) if mass > 0 else 0.0

        allowed = set(allowed_models) if allowed_models else None
        predictions: list[Prediction] = []
        for model_index, model_id in enumerate(self.table.model_ids):
            if allowed is not None and model_id not in allowed:
                continue
            p_knn = self._weighted_mean(
                self.table.quality[neighbour_indices, model_index], neighbour_sims
            )
            prior = self._mixed_prior(
                self.prior_quality, self.global_quality, type_weights, model_index
            )
            p_hat = (
                weight * p_knn + (1.0 - weight) * prior if np.isfinite(p_knn) else prior
            )
            if learned is not None:
                p_hat = float(learned[model_index])
            cost_hat = self._weighted_mean(
                self.table.cost[neighbour_indices, model_index], neighbour_sims
            )
            if not np.isfinite(cost_hat):
                cost_hat = self._mixed_prior(
                    self.prior_cost, self.global_cost, type_weights, model_index
                )
            latency_hat = self._weighted_mean(
                self.table.latency[neighbour_indices, model_index], neighbour_sims
            )
            if not np.isfinite(latency_hat):
                latency_hat = self._mixed_prior(
                    self.prior_latency, self.global_latency, type_weights, model_index
                )
            output_hat = float("nan")
            spec = self.models.get(model_id)
            if spec is not None and self.table.output_tokens is not None:
                output_hat = self._weighted_mean(
                    self.table.output_tokens[neighbour_indices, model_index],
                    neighbour_sims,
                )
                if np.isfinite(output_hat):
                    reasoning_hat = self._weighted_mean(
                        self.table.reasoning_tokens[neighbour_indices, model_index],
                        neighbour_sims,
                    )
                    cost_hat = compute_cost(
                        spec,
                        query_tokens * self.prompt_token_ratio[model_index],
                        output_hat,
                        reasoning_hat if np.isfinite(reasoning_hat) else 0.0,
                        0.0,
                        latency_hat,
                    ).total_usd
            constraints_ok = True
            if max_cost is not None and cost_hat > max_cost:
                constraints_ok = False
            if max_latency_ms is not None and latency_hat > max_latency_ms:
                constraints_ok = False
            predictions.append(
                Prediction(
                    task_id=task.task_id,
                    model_id=model_id,
                    predicted_quality=float(min(max(p_hat, 0.0), 1.0)),
                    predicted_cost=float(max(cost_hat, 0.0)),
                    reason="",
                    predicted_output_tokens=float(output_hat),
                    task_type=guessed_type,
                    neighbors=self._neighbours(
                        neighbour_indices, neighbour_sims, model_index, model_id
                    ),
                    constraints_ok=constraints_ok,
                )
            )

        predictions.sort(
            key=lambda item: (-item.predicted_quality, item.predicted_cost)
        )
        eligible = [item for item in predictions if item.constraints_ok]
        above_tau = [item for item in eligible if item.predicted_quality >= self.tau]
        selected: Prediction | None = None
        if self.lam is not None and eligible:
            lam = self.lam
            selected = max(
                eligible,
                key=lambda item: (
                    item.predicted_quality - lam * item.predicted_cost,
                    -item.predicted_cost,
                    item.model_id,
                ),
            )
            reason = (
                f"tukar-tambah: p_hat - lambda*biaya terbesar (lambda={lam:g}); "
                f"skor={selected.predicted_quality - lam * selected.predicted_cost:.3f}"
            )
        elif above_tau:
            selected = min(
                above_tau,
                key=lambda item: (
                    item.predicted_cost,
                    -item.predicted_quality,
                    item.model_id,
                ),
            )
            reason = (
                f"p_hat={selected.predicted_quality:.3f} >= tau={self.tau:.2f}; "
                f"model termurah di antara kandidat yang memenuhi batasan"
            )
        elif eligible:
            selected = max(
                eligible,
                key=lambda item: (
                    item.predicted_quality,
                    -item.predicted_cost,
                    item.model_id,
                ),
            )
            reason = f"tidak ada p_hat >= tau={self.tau:.2f}; pilih kualitas tertinggi yang memenuhi batasan"
        elif predictions:
            selected = max(predictions, key=lambda item: item.predicted_quality)
            selected.constraints_ok = False
            reason = "semua kandidat melanggar batasan; pilih kualitas tertinggi dan tandai pelanggaran"
        else:
            reason = "tidak ada model yang diizinkan"

        ambiguous = False
        if selected is not None:
            ambiguous = abs(selected.predicted_quality - self.tau) <= self.margin
            selected.reason = (
                f"kNN mass={mass:.2f}, w={weight:.3f}; {reason}; "
                f"prediksi biaya=${selected.predicted_cost:.6f}"
                + ("; ambigu di sekitar tau" if ambiguous else "")
            )
        return RoutingDecision(
            selected=selected,
            predictions=predictions,
            reason=reason,
            ambiguous=ambiguous,
        )

    @staticmethod
    def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
        if values.size == 0 or weights.size == 0:
            return float("nan")
        mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
        if not mask.any():
            return float("nan")
        return float(np.average(values[mask], weights=weights[mask]))

    def _neighbours(
        self,
        indices: list[int],
        similarities: np.ndarray,
        model_index: int,
        model_id: str,
    ) -> list[dict[str, object]]:
        rows = []
        for position, index in enumerate(indices):
            rows.append(
                {
                    "task_id": self.table.task_ids[index],
                    "similarity": float(similarities[position]),
                    "task_type": self.table.task_types[index],
                    "dataset": self.table.datasets[index],
                    "model_id": model_id,
                    "pass_rate": float(self.table.quality[index, model_index]),
                    "cost": float(self.table.cost[index, model_index]),
                }
            )
        return rows


@dataclass
class VerificationResult:
    accepted: bool
    generation: GenerationResult
    execution: ExecutionResult


class ExecutionVerifier:
    """Step 5: execute cheap candidates before escalating to a stronger model."""

    def __init__(self, backend: ModelBackend, timeout_seconds: float = 10.0) -> None:
        self.backend = backend
        self.timeout_seconds = timeout_seconds

    def verify(
        self,
        task: Task,
        model: ModelSpec,
        prompt: str,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 1024,
        seed: int | None = None,
        run_id: int = 0,
    ) -> VerificationResult:
        generation = self.backend.generate(
            task,
            model,
            prompt,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
            run_id=run_id,
        )
        execution = evaluate_candidate(
            task, generation.text, timeout_seconds=self.timeout_seconds
        )
        accepted = execution.compile_ok and execution.sample_tests_ok
        return VerificationResult(
            accepted=accepted, generation=generation, execution=execution
        )


def compute_rci(
    quality: np.ndarray,
    cost: np.ndarray,
    selections: list[int] | np.ndarray,
) -> dict[str, float]:
    """Domination-based Routing Collapse Index.

    The original EquiRouter RCI is tied to its ranking construction. This
    adaptation answers a narrower, auditable question: how often is the chosen
    model strictly dominated by another model (higher quality, lower cost)?
    It also reports normalized quality regret and cost premium.
    """
    quality = np.asarray(quality, dtype=float)
    cost = np.asarray(cost, dtype=float)
    selections = np.asarray(selections, dtype=int)
    if quality.shape != cost.shape:
        raise ValueError("quality and cost must have the same shape")
    if len(selections) != quality.shape[0]:
        raise ValueError("selections length must match tasks")
    dominated = 0
    quality_regrets = []
    cost_premiums = []
    for task_index, model_index in enumerate(selections):
        q = quality[task_index, model_index]
        c = cost[task_index, model_index]
        if not np.isfinite(q) or not np.isfinite(c):
            continue
        q_row = quality[task_index]
        c_row = cost[task_index]
        dominates = (
            np.isfinite(q_row)
            & np.isfinite(c_row)
            & (q_row >= q)
            & (c_row <= c)
            & ((q_row > q) | (c_row < c))
        )
        if dominates.any():
            dominated += 1
        finite_q = q_row[np.isfinite(q_row)]
        finite_c = c_row[np.isfinite(c_row) & (c_row >= 0)]
        if finite_q.size:
            q_best = float(np.max(finite_q))
            q_worst = float(np.min(finite_q))
            quality_regrets.append(
                (q_best - q) / (q_best - q_worst) if q_best > q_worst else 0.0
            )
        if finite_c.size:
            c_best = float(np.min(finite_c))
            cost_premiums.append((c - c_best) / c_best if c_best > 0 else 0.0)
    count = max(len(selections), 1)
    return {
        "rci_dominated_fraction": dominated / count,
        "rci_quality_regret": float(np.mean(quality_regrets))
        if quality_regrets
        else 0.0,
        "rci_cost_premium": float(np.mean(cost_premiums)) if cost_premiums else 0.0,
    }
