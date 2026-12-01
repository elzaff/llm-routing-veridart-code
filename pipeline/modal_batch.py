"""Batch generation on Modal with vLLM (offline engine, one A10 per model).

Batching is how a self-hosted model is actually served, so per-request cost is
the amortised GPU time: generate_seconds / (prompts x samples). Model load
(cold start) is reported separately and not charged per request.
"""

from __future__ import annotations

import os
import time

import modal

APP_NAME = "kp-llm-routing"
# Pin A10 so Modal cannot fall back to the slower L4.
GPUS = ["A10"]
GPU_USD_PER_SECOND = {
    "L4": 0.000222, "A10G": 0.000306, "L40S": 0.000542, "A100-80GB": 0.000694
}
PRICE_DATE = "2026-11-10"
MINUTES = 60

# key -> (HF repo, revision or None, cache volume, chat template kwargs)
POOL = {
    "qwen3-1.7b": (
        "Qwen/Qwen3-1.7B",
        "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "llm-routing-lab-qwen-1-7b-hf-cache",
        {"enable_thinking": False},
    ),
    "qwen3-4b": (
        "Qwen/Qwen3-4B-Instruct-2507",
        "cdbee75f17c01a7cc42f958dc650907174af0554",
        "llm-routing-lab-hf-cache",
        {},
    ),
    "qwen3-4b-original": (
        "Qwen/Qwen3-4B",
        "1cfa9a7208912126459214e8b04321603b3df60c",
        "llm-routing-lab-qwen-4b-original-hf-cache",
        {"enable_thinking": False},
    ),
    "qwen3-8b": (
        "Qwen/Qwen3-8B",
        "b968826d9c46dd6066d109eabc6255188de91218",
        "llm-routing-lab-qwen-8b-hf-cache",
        {"enable_thinking": False},
    ),
    "phi-4-mini": (
        "microsoft/Phi-4-mini-instruct",
        None,
        "llm-routing-pilot-phi4-mini-hf-cache",
        {},
    ),
    "qwen3.8-27b": (
        "Qwen/Qwen3.8-27B",
        "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
        "llm-routing-lab-qwen38-judge-hf-cache",
        {"enable_thinking": False},
    ),
}
CONTEXT_WINDOWS = {
    "qwen3-1.7b": 32768,
    "qwen3-4b": 262144,
    "qwen3-4b-original": 40960,
    "qwen3-8b": 32768,
    "phi-4-mini": 131072,
    "qwen3.8-27b": 32768,
}
# Too big for 24 GB cards.
LARGE = {"qwen3.8-27b"}
# Thinking on is a separate pool entry on the same weights. Qwen3-4B-Instruct has
# no enable_thinking in its chat template and Phi-4-mini has no such mode.
THINKING = {
    "qwen3-1.7b-think": "qwen3-1.7b",
    "qwen3-4b-original-think": "qwen3-4b-original",
    "qwen3-8b-think": "qwen3-8b",
    "qwen3.8-27b-think": "qwen3.8-27b",
}
THINK_MAX_TOKENS = 16384
# Qwen3 model card: thinking 0.6/0.95, no thinking 0.7/0.8, top_k 20, never greedy.
# Qwen3.8-27B: generation_config.json (temperature 1.0, top_p 0.95, top_k 20).
# Phi-4-mini ships no sampling defaults, so it takes the no-thinking values.
SAMPLING = {
    "qwen3-1.7b": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    "qwen3-4b": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    "qwen3-4b-original": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    "qwen3-8b": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    "phi-4-mini": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    "qwen3.8-27b": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
    "qwen3-1.7b-think": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
    "qwen3-4b-original-think": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
    "qwen3-8b-think": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
    "qwen3.8-27b-think": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
}


def split_thinking(token_ids: list[int], end_id: int) -> tuple[list[int], int]:
    """Answer tokens after the last </think>, and how many tokens came before them."""
    if end_id not in token_ids:
        return [], len(token_ids)  # cut off while still thinking: no answer
    cut = len(token_ids) - token_ids[::-1].index(end_id)
    return token_ids[cut:], cut


volumes = {
    f"/cache/{key}": modal.Volume.from_name(volume, create_if_missing=True)
    for key, (_, _, volume, _) in POOL.items()
}

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0", "huggingface_hub==0.36.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)

app = modal.App(APP_NAME)


def _generate(
    key: str, prompts: list[str], n: int, max_tokens: int, seed: int, latency_probe: bool = False
) -> dict:
    base = THINKING.get(key, key)
    thinking = key in THINKING
    repo, revision, _, chat_kwargs = POOL[base]
    if thinking:
        chat_kwargs = {**chat_kwargs, "enable_thinking": True}
    os.environ["HF_HOME"] = f"/cache/{base}"
    from huggingface_hub import model_info
    from vllm import LLM, SamplingParams

    started = time.perf_counter()
    engine = LLM(
        model=repo,
        revision=revision,
        dtype="bfloat16",
        max_model_len=max_tokens + 4096,
        gpu_memory_utilization=0.88,
        seed=seed,
    )
    loaded = time.perf_counter()
    params = SamplingParams(n=n, max_tokens=max_tokens, seed=seed, min_p=0.0, **SAMPLING[key])
    if latency_probe:
        warmup = min(5, len(prompts))
        for prompt in prompts[:warmup]:
            engine.chat(
                [[{"role": "user", "content": prompt}]],
                sampling_params=params,
                chat_template_kwargs=chat_kwargs or None,
                use_tqdm=False,
            )
        latency_samples = []
        for prompt in prompts[warmup:]:
            request_started = time.perf_counter()
            output = engine.chat(
                [[{"role": "user", "content": prompt}]],
                sampling_params=params,
                chat_template_kwargs=chat_kwargs or None,
                use_tqdm=False,
            )[0]
            latency_samples.append(
                {
                    "latency_ms": (time.perf_counter() - request_started) * 1000.0,
                    "prompt_tokens": len(output.prompt_token_ids or []),
                    "output_tokens": len(output.outputs[0].token_ids),
                    "finish_reason": str(output.outputs[0].finish_reason or ""),
                }
            )
        finished = time.perf_counter()
        volumes[f"/cache/{base}"].commit()
        resolved = revision or model_info(repo).sha
        import torch

        device = torch.cuda.get_device_name(0)
        gpu = (
            "A100-80GB" if "A100" in device else "L40S" if "L40" in device
            else "A10G" if "A10" in device else "L4"
        )
        return {
            "key": key,
            "repo": repo,
            "revision": resolved,
            "gpu": gpu,
            "device": device,
            "gpu_price_date": PRICE_DATE,
            "sampling": SAMPLING[key],
            "max_tokens": max_tokens,
            "load_seconds": loaded - started,
            "warmup_requests": warmup,
            "concurrency": 1,
            "latency_samples": latency_samples,
            "probe_seconds": finished - loaded,
        }
    outputs = engine.chat(
        [[{"role": "user", "content": prompt}] for prompt in prompts],
        sampling_params=params,
        chat_template_kwargs=chat_kwargs or None,
        use_tqdm=False,
    )
    finished = time.perf_counter()
    volumes[f"/cache/{base}"].commit()
    resolved = revision or model_info(repo).sha
    import torch

    tokenizer = engine.get_tokenizer()
    end_id = tokenizer.convert_tokens_to_ids("</think>")

    def sample_row(sample) -> dict:
        token_ids = list(sample.token_ids)
        answer, reasoning = split_thinking(token_ids, end_id) if thinking else (token_ids, 0)
        return {
            "text": tokenizer.decode(answer, skip_special_tokens=True) if thinking else sample.text,
            "output_tokens": len(token_ids),
            "reasoning_tokens": reasoning,
            "finish_reason": str(sample.finish_reason or ""),
        }

    device = torch.cuda.get_device_name(0)
    gpu = (
        "A100-80GB" if "A100" in device else "L40S" if "L40" in device
        else "A10G" if "A10" in device else "L4"
    )
    return {
        "key": key,
        "repo": repo,
        "revision": resolved,
        "gpu": gpu,
        "device": device,
        "gpu_price_date": PRICE_DATE,
        "sampling": SAMPLING[key],
        "max_tokens": max_tokens,
        "load_seconds": loaded - started,
        "generate_seconds": finished - loaded,
        "results": [
            {
                "prompt_tokens": len(output.prompt_token_ids or []),
                "samples": [sample_row(sample) for sample in output.outputs],
            }
            for output in outputs
        ],
    }


@app.function(image=image, gpu=GPUS, cpu=4, memory=16384, timeout=720 * MINUTES, volumes=volumes)
def generate_batch(*args) -> dict:
    return _generate(*args)


@app.function(image=image, gpu=GPUS, cpu=4, memory=16384, timeout=720 * MINUTES, volumes=volumes)
def generate_latency_probe(*args) -> dict:
    return _generate(*args, latency_probe=True)


@app.function(
    image=image, gpu="L40S", cpu=4, memory=16384, timeout=720 * MINUTES, volumes=volumes
)
def generate_batch_l40s(*args) -> dict:
    return _generate(*args)


@app.function(
    image=image, gpu="A100-80GB", cpu=8, memory=65536, timeout=720 * MINUTES, volumes=volumes
)
def generate_batch_large(*args) -> dict:
    return _generate(*args)
