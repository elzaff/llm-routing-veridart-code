"""Private serverless Qwen inference and explicit multi-model comparison on Modal."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import modal


APP_NAME = "llm-routing-lab"
HF_CACHE_PATH = "/root/.cache/huggingface"
JUDGE_MODEL_ID = "Qwen/Qwen3.8-27B"
JUDGE_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
JUDGE_CLASS_NAME = "Qwen38Judge"
JUDGE_MAX_TOKENS = 512
MINUTES = 60

# Relative cost is a parameter-count proxy per generated token, not measured billing.
# Capability scores below are routing priors for the demo, not measured Qwen quality.
MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "qwen_1_7b": {
        "label": "Qwen3 1.7B",
        "model_id": "Qwen/Qwen3-1.7B",
        "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "class_name": "Qwen17B",
        "relative_cost": 1.0,
        "capability_score": 0.45,
        "capabilities": ["general chat", "multilingual", "reasoning", "coding"],
    },
    "qwen_4b": {
        "label": "Qwen3 4B Instruct",
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "class_name": "Qwen4B",
        "relative_cost": 2.35,
        "capability_score": 0.66,
        "capabilities": ["instruction following", "multilingual", "reasoning", "math", "coding"],
    },
    "qwen_8b": {
        "label": "Qwen3 8B",
        "model_id": "Qwen/Qwen3-8B",
        "revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "class_name": "Qwen8B",
        "relative_cost": 4.71,
        "capability_score": 0.82,
        "capabilities": ["instruction following", "multilingual", "reasoning", "math", "coding"],
    },
}

hf_caches = {
    # Reuse existing 4B cache; separate volumes avoid concurrent model-cache writes.
    "qwen_1_7b": modal.Volume.from_name("llm-routing-lab-qwen-1-7b-hf-cache", create_if_missing=True),
    "qwen_4b": modal.Volume.from_name("llm-routing-lab-hf-cache", create_if_missing=True),
    "qwen_8b": modal.Volume.from_name("llm-routing-lab-qwen-8b-hf-cache", create_if_missing=True),
    "qwen38_judge": modal.Volume.from_name("llm-routing-lab-qwen38-judge-hf-cache", create_if_missing=True),
}

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0", "huggingface_hub==0.36.0")
    .env({"HF_HOME": HF_CACHE_PATH, "HF_XET_HIGH_PERFORMANCE": "1"})
)

app = modal.App(APP_NAME)


class _VllmModel:
    model_id: str
    revision: str

    def _load_model(self) -> None:
        from vllm import LLM

        self.engine = LLM(
            model=self.model_id,
            revision=self.revision,
            dtype="bfloat16",
            max_model_len=8192,
            gpu_memory_utilization=0.88,
        )

    def _generate(self, prompt: str, max_new_tokens: int, temperature: float) -> str:
        from vllm import SamplingParams

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt tidak boleh kosong.")
        if len(prompt) > 12000:
            raise ValueError("Prompt maksimal 12.000 karakter.")
        if isinstance(max_new_tokens, bool) or not 1 <= int(max_new_tokens) <= 1024:
            raise ValueError("max_new_tokens harus antara 1 dan 1.024.")
        temperature = float(temperature)
        if not math.isfinite(temperature) or not 0 <= temperature <= 1.5:
            raise ValueError("temperature harus antara 0 dan 1,5.")

        outputs = self.engine.chat(
            [{"role": "user", "content": prompt}],
            sampling_params=SamplingParams(
                max_tokens=int(max_new_tokens),
                temperature=temperature,
                top_p=0.8,
                top_k=20,
            ),
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )
        return outputs[0].outputs[0].text.strip()


@app.cls(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=20 * MINUTES,
    scaledown_window=300,
    max_containers=1,
    volumes={HF_CACHE_PATH: hf_caches["qwen_1_7b"]},
)
class Qwen17B(_VllmModel):
    model_id = MODEL_REGISTRY["qwen_1_7b"]["model_id"]
    revision = MODEL_REGISTRY["qwen_1_7b"]["revision"]

    @modal.enter()
    def load_model(self) -> None:
        self._load_model()
        hf_caches["qwen_1_7b"].commit()

    @modal.method()
    def generate(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.7) -> str:
        return self._generate(prompt, max_new_tokens, temperature)


@app.cls(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=20 * MINUTES,
    scaledown_window=300,
    max_containers=1,
    volumes={HF_CACHE_PATH: hf_caches["qwen_4b"]},
)
class Qwen4B(_VllmModel):
    model_id = MODEL_REGISTRY["qwen_4b"]["model_id"]
    revision = MODEL_REGISTRY["qwen_4b"]["revision"]

    @modal.enter()
    def load_model(self) -> None:
        self._load_model()
        hf_caches["qwen_4b"].commit()

    @modal.method()
    def generate(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.7) -> str:
        return self._generate(prompt, max_new_tokens, temperature)


@app.cls(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=20 * MINUTES,
    scaledown_window=300,
    max_containers=1,
    volumes={HF_CACHE_PATH: hf_caches["qwen_8b"]},
)
class Qwen8B(_VllmModel):
    model_id = MODEL_REGISTRY["qwen_8b"]["model_id"]
    revision = MODEL_REGISTRY["qwen_8b"]["revision"]

    @modal.enter()
    def load_model(self) -> None:
        self._load_model()
        hf_caches["qwen_8b"].commit()

    @modal.method()
    def generate(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.7) -> str:
        return self._generate(prompt, max_new_tokens, temperature)


@app.cls(
    image=image,
    gpu="A100-80GB",
    cpu=8,
    memory=32768,
    timeout=45 * MINUTES,
    scaledown_window=120,
    max_containers=1,
    volumes={HF_CACHE_PATH: hf_caches["qwen38_judge"]},
)
class Qwen38Judge:
    """Private Qwen3.8 judge; kept separate from answer-routing candidates."""

    @modal.enter()
    def load_model(self) -> None:
        from vllm import LLM

        self.engine = LLM(
            model=JUDGE_MODEL_ID,
            revision=JUDGE_REVISION,
            dtype="bfloat16",
            max_model_len=8192,
            gpu_memory_utilization=0.90,
        )
        hf_caches["qwen38_judge"].commit()

    @modal.method()
    def score_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, str]]:
        from vllm import SamplingParams

        if not requests or len(requests) > 4:
            raise ValueError("Judge batch harus berisi 1–4 prompt.")
        conversations = [request["messages"] for request in requests]
        outputs = self.engine.chat(
            conversations,
            sampling_params=SamplingParams(max_tokens=JUDGE_MAX_TOKENS, temperature=0.0, top_p=1.0),
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )
        return [
            {"query_id": str(request["query_id"]), "text": output.outputs[0].text.strip()}
            for request, output in zip(requests, outputs)
        ]


def _invoke(model_key: str, prompt: str, max_new_tokens: int, temperature: float) -> dict[str, Any]:
    metadata = MODEL_REGISTRY[model_key]
    started = time.perf_counter()
    error = None
    for attempt in range(3):
        try:
            model_cls = modal.Cls.from_name(APP_NAME, metadata["class_name"])
            answer = model_cls().generate.remote(prompt, max_new_tokens, temperature)
            return {
                "model_key": model_key,
                "label": metadata["label"],
                "model_id": metadata["model_id"],
                "relative_cost": metadata["relative_cost"],
                "capabilities": metadata["capabilities"],
                "answer": answer,
                "elapsed_seconds": time.perf_counter() - started,
            }
        except Exception as exc:
            error = str(exc)
            if attempt < 2 and "getaddrinfo failed" in error.lower():
                time.sleep(2 ** attempt)
                continue
            break
    return {
        "model_key": model_key,
        "label": metadata["label"],
        "model_id": metadata["model_id"],
        "relative_cost": metadata["relative_cost"],
        "capabilities": metadata["capabilities"],
        "answer": None,
        "error": error or "Inferensi Modal gagal.",
        "elapsed_seconds": time.perf_counter() - started,
    }


def generate_on_modal(
    model_key: str,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
) -> dict[str, Any]:
    """Invoke only selected model via authenticated local Modal SDK credentials."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"model_key harus salah satu dari: {', '.join(MODEL_REGISTRY)}")
    result = _invoke(model_key, prompt, max_new_tokens, temperature)
    if result.get("error"):
        raise RuntimeError(result["error"])
    return result


def judge_on_modal(requests: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Score a small batch with the separately hosted Qwen3.8 judge."""
    judge_cls = modal.Cls.from_name(APP_NAME, JUDGE_CLASS_NAME)
    return judge_cls().score_batch.remote(requests)


def compare_on_modal(
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    model_keys: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Run selected candidates concurrently; can start one L4 container per model."""
    selected_keys = model_keys or list(MODEL_REGISTRY)
    invalid = set(selected_keys) - set(MODEL_REGISTRY)
    if invalid:
        raise ValueError(f"model_keys harus salah satu dari: {', '.join(MODEL_REGISTRY)}")
    with ThreadPoolExecutor(max_workers=len(selected_keys)) as pool:
        futures = [
            pool.submit(_invoke, key, prompt, max_new_tokens, temperature)
            for key in selected_keys
        ]
        return [future.result() for future in futures]
