"""Core data structures shared by the pipeline.

The schema is deliberately boring: JSON-serialisable dataclasses that can be
written to JSONL, loaded into pandas, and audited without hidden state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


TASK_TYPES = (
    "function_writing",
    "algorithm",
    "code_reasoning",
    "data_science",
    "bug_fixing",
)

TASK_TYPE_LABELS = {
    "function_writing": "menulis fungsi",
    "algorithm": "soal algoritma",
    "code_reasoning": "menalar kode",
    "data_science": "data science",
    "bug_fixing": "memperbaiki kode",
}


@dataclass
class Task:
    task_id: str
    dataset: str
    task_type: str
    prompt: str
    description: str = ""
    signature: str = ""
    examples: str = ""
    sample_tests: list[str] = field(default_factory=list)
    tests: list[str] = field(default_factory=list)
    reference_solution: str = ""
    entry_point: str = ""
    language: str = "python"
    difficulty: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "Task":
        known = {name for name in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        payload = {key: value for key, value in row.items() if key in known}
        payload.setdefault("sample_tests", [])
        payload.setdefault("tests", [])
        payload.setdefault("metadata", {})
        return cls(**payload)


@dataclass
class ModelSpec:
    model_id: str
    family: str
    hosting: str  # "api" | "self_hosted" | "mock"
    version: str = ""
    price_input_per_mtok: float = 0.0
    price_output_per_mtok: float = 0.0
    price_reasoning_per_mtok: float | None = None
    reasoning_in_output: bool = True
    gpu_cost_per_second: float = 0.0
    gpu_utilization: float = 0.8
    # Self-host serving profile measured at the deployment concurrency (e.g. with
    # `vllm bench serve --max-concurrency N`). Zero TPOT = use measured latency.
    serving_concurrency: int = 1
    selfhost_ttft_ms: float = 0.0
    selfhost_tpot_ms: float = 0.0
    context_window: int = 0
    is_reasoning: bool = False
    mock_quality: dict[str, float] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "ModelSpec":
        known = {name for name in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        payload = {key: value for key, value in row.items() if key in known}
        payload.setdefault("mock_quality", {})
        return cls(**payload)


@dataclass
class RunRecord:
    task_id: str
    dataset: str
    task_type: str
    split: str
    fold: int | None
    model_id: str
    model_version: str
    hosting: str
    run_id: int
    temperature: float
    top_p: float
    max_tokens: int
    prompt_tokens: int
    output_tokens: int
    reasoning_tokens: int
    ttft_ms: float
    total_latency_ms: float
    tokens_per_second: float
    compile_ok: bool
    sample_tests_ok: bool
    full_tests_ok: bool
    passed_tests: int
    total_tests: int
    cost_usd: float
    cost_source: str
    price_snapshot_date: str
    raw_output_path: str = ""
    error: str = ""
    finish_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "RunRecord":
        known = {name for name in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        payload = {key: value for key, value in row.items() if key in known}
        return cls(**payload)


@dataclass
class Prediction:
    task_id: str
    model_id: str
    predicted_quality: float
    predicted_cost: float
    reason: str
    predicted_output_tokens: float = float("nan")
    task_type: str = ""
    neighbors: list[dict[str, Any]] = field(default_factory=list)
    constraints_ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionResult:
    compile_ok: bool
    sample_tests_ok: bool
    full_tests_ok: bool
    passed_tests: int
    total_tests: int
    sample_passed: int = 0
    sample_total: int = 0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
