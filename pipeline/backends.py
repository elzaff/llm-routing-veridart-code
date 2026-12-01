"""Model backends: deterministic mock, OpenAI-compatible API, and vLLM."""

from __future__ import annotations

import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .prompts import estimate_tokens
from .schema import ModelSpec, Task


@dataclass
class GenerationResult:
    text: str
    model_id: str
    prompt_tokens: int
    output_tokens: int
    reasoning_tokens: int
    ttft_ms: float
    total_latency_ms: float
    finish_reason: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def tokens_per_second(self) -> float:
        generation_ms = max(self.total_latency_ms - self.ttft_ms, 1.0)
        return self.output_tokens / (generation_ms / 1000.0)


class ModelBackend:
    def generate(
        self,
        task: Task,
        model: ModelSpec,
        prompt: str,
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: int | None = None,
        run_id: int = 0,
    ) -> GenerationResult:
        raise NotImplementedError


class MockBackend(ModelBackend):
    """Deterministic, dependency-free backend for demos and unit tests."""

    def __init__(
        self,
        default_quality: float = 0.5,
        base_ttft_ms: float = 350.0,
        tokens_per_second: float = 45.0,
        seed: int = 42,
    ) -> None:
        self.default_quality = default_quality
        self.base_ttft_ms = base_ttft_ms
        self.tokens_per_second = tokens_per_second
        self.seed = seed

    def _entry_point(self, task: Task) -> str:
        if task.entry_point:
            return task.entry_point
        match = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", task.signature or "")
        return match.group(1) if match else ""

    def generate(
        self,
        task: Task,
        model: ModelSpec,
        prompt: str,
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: int | None = None,
        run_id: int = 0,
    ) -> GenerationResult:
        rng = random.Random(
            f"{seed if seed is not None else self.seed}:{task.task_id}:{model.model_id}:{run_id}"
        )
        quality = model.mock_quality.get(task.task_type, self.default_quality)
        quality = min(max(quality, 0.0), 1.0)
        success = rng.random() < quality
        if success and task.reference_solution.strip():
            text = task.reference_solution.strip()
        elif success:
            text = "def solution(*args, **kwargs):\n    return None\n"
        else:
            entry = self._entry_point(task)
            if entry:
                text = f"def {entry}(*args, **kwargs):\n    return None\n"
            else:
                text = "raise NotImplementedError('mock failure')\n"

        prompt_tokens = estimate_tokens(prompt)
        output_tokens = max(1, estimate_tokens(text))
        reasoning_tokens = 0
        if model.is_reasoning:
            reasoning_tokens = int(output_tokens * 0.35)
            if not model.reasoning_in_output:
                output_tokens += reasoning_tokens
        ttft = self.base_ttft_ms * rng.uniform(0.7, 1.3)
        generation_ms = output_tokens / max(self.tokens_per_second, 1.0) * 1000.0
        total = ttft + generation_ms
        return GenerationResult(
            text=text,
            model_id=model.model_id,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            ttft_ms=ttft,
            total_latency_ms=total,
            finish_reason="stop",
            raw={"mock": True, "success": success, "quality": quality},
        )


class OpenAIBackend(ModelBackend):
    """OpenAI-compatible chat-completions backend with streaming TTFT."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout

    def _client(self):
        from openai import OpenAI

        kwargs: dict[str, Any] = {
            "api_key": self.api_key or "EMPTY",
            "timeout": self.timeout,
        }
        if self.base_url:
            kwargs["base_url"] = self.base_url
        return OpenAI(**kwargs)

    def generate(
        self,
        task: Task,
        model: ModelSpec,
        prompt: str,
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: int | None = None,
        run_id: int = 0,
    ) -> GenerationResult:
        client = self._client()
        messages = [{"role": "user", "content": prompt}]
        base_kwargs: dict[str, Any] = {
            "model": model.model_id,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
        }
        if seed is not None:
            base_kwargs["seed"] = seed
        if model.is_reasoning:
            base_kwargs["max_completion_tokens"] = max_tokens
        else:
            base_kwargs["max_tokens"] = max_tokens
        try:
            return self._stream(client, base_kwargs, model, prompt)
        except Exception as first_error:
            try:
                return self._blocking(client, base_kwargs, model, prompt)
            except Exception as second_error:
                if model.is_reasoning:
                    retry_kwargs = dict(base_kwargs)
                    retry_kwargs.pop("temperature", None)
                    retry_kwargs.pop("top_p", None)
                    retry_kwargs.pop("seed", None)
                    try:
                        return self._blocking(client, retry_kwargs, model, prompt)
                    except Exception as third_error:
                        raise RuntimeError(
                            f"generation failed for {model.model_id}: "
                            f"{first_error!r} / {second_error!r} / {third_error!r}"
                        ) from third_error
                raise RuntimeError(
                    f"generation failed for {model.model_id}: {first_error!r} / {second_error!r}"
                ) from second_error

    def _stream(
        self,
        client: Any,
        base_kwargs: dict[str, Any],
        model: ModelSpec,
        prompt: str,
    ) -> GenerationResult:
        start = time.perf_counter()
        stream = client.chat.completions.create(
            **base_kwargs,
            stream=True,
            stream_options={"include_usage": True},
        )
        chunks: list[str] = []
        ttft_ms = 0.0
        usage = None
        finish_reason = ""
        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if choices:
                delta = getattr(choices[0], "delta", None)
                content = getattr(delta, "content", None) if delta is not None else None
                if content:
                    if ttft_ms == 0.0:
                        ttft_ms = (time.perf_counter() - start) * 1000.0
                    chunks.append(content)
                reason = getattr(choices[0], "finish_reason", None)
                if reason:
                    finish_reason = str(reason)
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                usage = chunk_usage
        total_ms = (time.perf_counter() - start) * 1000.0
        text = "".join(chunks)
        return self._result(
            text,
            model,
            prompt,
            usage,
            ttft_ms,
            total_ms,
            finish_reason,
            {"stream": True},
        )

    def _blocking(
        self,
        client: Any,
        base_kwargs: dict[str, Any],
        model: ModelSpec,
        prompt: str,
    ) -> GenerationResult:
        start = time.perf_counter()
        response = client.chat.completions.create(**base_kwargs)
        total_ms = (time.perf_counter() - start) * 1000.0
        choice = response.choices[0]
        text = choice.message.content or ""
        finish_reason = str(choice.finish_reason or "")
        return self._result(
            text,
            model,
            prompt,
            getattr(response, "usage", None),
            0.0,
            total_ms,
            finish_reason,
            {"stream": False, "ttft_estimated": False},
        )

    def _result(
        self,
        text: str,
        model: ModelSpec,
        prompt: str,
        usage: Any,
        ttft_ms: float,
        total_ms: float,
        finish_reason: str,
        raw: dict[str, Any],
    ) -> GenerationResult:
        prompt_tokens = (
            getattr(usage, "prompt_tokens", None) if usage is not None else None
        )
        output_tokens = (
            getattr(usage, "completion_tokens", None) if usage is not None else None
        )
        reasoning_tokens = 0
        if usage is not None:
            details = getattr(usage, "completion_tokens_details", None)
            if details is not None:
                reasoning_tokens = int(getattr(details, "reasoning_tokens", 0) or 0)
        if prompt_tokens is None:
            prompt_tokens = estimate_tokens(prompt)
        if output_tokens is None:
            output_tokens = estimate_tokens(text)
        return GenerationResult(
            text=text,
            model_id=model.model_id,
            prompt_tokens=int(prompt_tokens),
            output_tokens=int(output_tokens),
            reasoning_tokens=reasoning_tokens,
            ttft_ms=float(ttft_ms),
            total_latency_ms=float(total_ms),
            finish_reason=finish_reason,
            raw=raw,
        )


class VLLMBackend(OpenAIBackend):
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 180.0,
    ) -> None:
        super().__init__(
            base_url=base_url
            or os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"),
            api_key=api_key or os.environ.get("VLLM_API_KEY", "EMPTY"),
            timeout=timeout,
        )


def build_backend(name: str, **kwargs: Any) -> ModelBackend:
    lowered = name.lower()
    if lowered == "mock":
        return MockBackend(**kwargs)
    if lowered == "openai":
        return OpenAIBackend(**kwargs)
    if lowered == "vllm":
        return VLLMBackend(**kwargs)
    raise ValueError(f"unknown backend: {name}")
