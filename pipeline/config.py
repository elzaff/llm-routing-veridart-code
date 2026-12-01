"""Configuration loading for models and experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .schema import ModelSpec


@dataclass
class ExperimentConfig:
    seed: int = 42
    folds: int = 5
    repeats: int = 3
    temperature: float = 0.2
    top_p: float = 0.95
    max_tokens: int = 1024
    k: int = 5
    kappa: float = 4.0
    tau: float = 0.75
    ragu_margin: float = 0.05
    # False: the router guesses the task type (main setting). True: upper bound.
    given_task_type: bool = False
    # "knn" (kNN + shrinkage) or "ridge" (learned per-model pass-rate regression).
    quality_model: str = "knn"
    # Validation quality given up in nested selection for a cheaper setting.
    quality_tolerance: float = 0.01
    bootstrap_samples: int = 1000
    confidence: float = 0.95
    price_snapshot_date: str = ""
    strongest_model_id: str | None = None
    output_dir: str = "runs"
    max_workers: int = 1
    execution_timeout_seconds: float = 10.0
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "ExperimentConfig":
        known = {name for name in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        payload = {key: value for key, value in row.items() if key in known}
        return cls(**payload)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return loaded


def load_models(path: str | Path) -> list[ModelSpec]:
    payload = load_yaml(path)
    rows = payload.get("models")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"models file must contain a non-empty 'models' list: {path}")
    models = [ModelSpec.from_dict(row) for row in rows]
    seen: set[str] = set()
    for model in models:
        if model.model_id in seen:
            raise ValueError(f"duplicate model_id: {model.model_id}")
        seen.add(model.model_id)
    return models


def load_experiment(path: str | Path | None) -> ExperimentConfig:
    if path is None:
        return ExperimentConfig()
    return ExperimentConfig.from_dict(load_yaml(path))


def models_by_id(models: list[ModelSpec]) -> dict[str, ModelSpec]:
    return {model.model_id: model for model in models}


def price_snapshot(path: str | Path | None) -> str:
    if path is None:
        return ""
    payload = load_yaml(path)
    return str(payload.get("price_snapshot_date", ""))
