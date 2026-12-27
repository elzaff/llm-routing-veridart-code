"""Single-sequence Qwen3 thinking decode on a shared Windows GPU."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer, StaticCache

from .prompts import render_prompt
from .schema import Task

CAPS = (16384, 24576)
CACHE_LEN = 26624  # The 40 matched prompts are all shorter than 2,048 tokens.
DUTY = 0.60


def _grouped_decode(module, query, key, value, attention_mask, scaling, **kwargs):
    # Batch 1, query length 1. Windows SDPA otherwise copies the entire 26k
    # cache once per query head before applying the mask.
    groups = key.shape[1]
    q = query.reshape(groups, -1, query.shape[-1])
    scores = torch.bmm(q, key[0].transpose(1, 2))
    scores.mul_(scaling).masked_fill_(attention_mask, -torch.inf)
    weights = scores.softmax(-1, dtype=torch.float32).to(value.dtype)
    return torch.bmm(weights, value[0]).view(1, 1, query.shape[1], -1), None


class Decoder:
    def __init__(self, path: Path, *, thinking=True):
        self.thinking = thinking
        self.temperature, self.top_p = (0.6, 0.95) if thinking else (0.7, 0.8)
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(21 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, device_map={'': 0}, dtype=torch.bfloat16, local_files_only=True,
            attn_implementation='sdpa', use_safetensors=True,
        ).eval()
        self.end_think = self.tokenizer.convert_tokens_to_ids('</think>')
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.cache = StaticCache(config=self.model.config, max_cache_len=CACHE_LEN)
        self.token = torch.zeros((1, 1), device='cuda', dtype=torch.long)
        self.pos = torch.zeros(1, device='cuda', dtype=torch.long)
        self.indices = torch.arange(CACHE_LEN, device='cuda')
        self.draw = torch.zeros(1, device='cuda')
        self.graph = torch.cuda.CUDAGraph()
        AttentionInterface.register('week11_grouped', _grouped_decode)
        self.model.set_attn_implementation('week11_grouped')
        self._capture()
        self.model.set_attn_implementation('sdpa')

    def _sample(self, logits):
        # Each mode captures a separate CUDA graph with its Week 9 sampling settings.
        values, ids = logits[0, -1].float().topk(20)
        probs = (values / self.temperature).softmax(-1)
        probs = probs.masked_fill(probs.cumsum(0) - probs >= self.top_p, 0)
        cdf = probs.cumsum(0)
        index = (cdf <= self.draw * cdf[-1]).sum().clamp_max(19)
        return ids.gather(0, index.view(1))

    def _step(self):
        mask = self.indices > self.pos
        result = self.model(self.token, past_key_values=self.cache, cache_position=self.pos,
                            attention_mask={'full_attention': mask}, use_cache=True, logits_to_keep=1)
        self.step_logits = result.logits
        self.token.copy_(self._sample(result.logits).view(1, 1))
        self.pos.add_(1)

    @torch.inference_mode()
    def _capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._step()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph):
            self._step()

    def prompt(self, task: Task):
        text = self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': render_prompt(task)}], tokenize=False,
            add_generation_prompt=True, enable_thinking=self.thinking,
        )
        return self.tokenizer(text, return_tensors='pt', add_special_tokens=False).input_ids.cuda()

    @torch.inference_mode()
    def _begin(self, ids):
        # Prefill at the actual prompt length, not the full static decode capacity.
        n = ids.shape[1]
        if n + CAPS[-1] > CACHE_LEN:
            raise ValueError('Prompt exceeds the validated context budget')
        result = self.model(ids, use_cache=True, logits_to_keep=1)
        for i, layer in enumerate(result.past_key_values.layers):
            self.cache.update(layer.keys, layer.values, i, {'cache_position': self.indices[:n]})
        self.pos.fill_(n)
        self.token.copy_(self._sample(result.logits).view(1, 1))

    @torch.inference_mode()
    def check(self, task: Task):
        """Compare captured decoding against uncached greedy inference before sampling."""
        ids = self.prompt(task)
        self.draw.zero_()
        self._begin(ids)
        for i in range(4):
            if i:
                self.graph.replay()
            expected = self.model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            # BF16 eager and fused reductions can round tied logits differently.
            if i:
                torch.testing.assert_close(
                    torch.nn.functional.cosine_similarity(self.step_logits[0, -1].float(), expected, dim=0),
                    expected.new_tensor(1.0), atol=0.003, rtol=0,
                )
            if expected.max() - expected[self.token.item()] > 0.5:
                raise RuntimeError(f'CUDA graph diverged at greedy token {i}')
            ids = torch.cat((ids, self.token), dim=1)

    @torch.inference_mode()
    def generate(self, task: Task, seed: int, check_resources, progress, caps=CAPS):
        ids = self.prompt(task)
        draws = torch.rand(caps[-1], device='cuda', generator=torch.Generator('cuda').manual_seed(seed))
        self.draw.copy_(draws[:1])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tokens, snapshots = [], []
        slept = 0.0
        start = block = heartbeat = time.perf_counter()
        self._begin(ids)
        for i in range(caps[-1]):
            if i:
                self.draw.copy_(draws[i:i + 1])
                self.graph.replay()
            token = self.token.item()
            tokens.append(token)
            stopped = token in self.eos
            n = i + 1
            if n % 8 == 0 or stopped:
                now = time.perf_counter()
                time.sleep((now - block) * (1 / DUTY - 1))
                slept += time.perf_counter() - now
                if now - heartbeat >= 1:
                    check_resources(torch.cuda.memory_reserved())
                    heartbeat = now
                if n % 512 == 0:
                    progress(n, time.perf_counter() - start)
                block = time.perf_counter()
            if stopped or n in caps:
                elapsed = time.perf_counter() - start
                reasoning = 0
                if self.thinking:
                    reasoning = tokens.index(self.end_think) + 1 if self.end_think in tokens else n
                row = dict(output_tokens=n, reasoning_tokens=reasoning, prompt_tokens=ids.shape[1],
                           finish_reason='stop' if stopped else 'length', seconds=elapsed - slept,
                           wall_seconds=elapsed, peak_vram_mib=torch.cuda.max_memory_reserved() / 2**20,
                           answer=self.tokenizer.decode(tokens[reasoning:], skip_special_tokens=True))
                snapshots.append(dict(row, max_tokens=caps[len(snapshots)]))
                if stopped:
                    for cap in caps[len(snapshots):]:
                        snapshots.append(dict(row, max_tokens=cap))
                    break
        return snapshots
