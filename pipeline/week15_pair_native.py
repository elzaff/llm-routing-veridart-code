"""Resume Pair100 direct rescues with native Transformers SDPA, not CUDA Graph.

On MCI, run this module in the isolated Pair100 directory before resuming
pipeline.week15_pair. The frozen sources, public choices and previous answers
stay intact. No private grading runs in this worker.
"""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import time

from .week15_pair import (CHECKPOINTS, EXPERT, FAST, MODES, ORDER, ROOT, _digest,
                          _meta, _path, _public, _row, choose, load, status)


def pending(sample, run):
    """Replay public purchases up to (but not including) the direct rescue."""
    before = {}
    required = []
    for i, t in enumerate(sample):
        drafts = {}
        for mode in ORDER:
            need, _ = choose(t, drafts)
            if mode != EXPERT and need != mode:
                continue
            if mode == FAST:
                required.append(i)
                break
            row = _row(mode, i, t, run)
            if 'full_tests_ok' in row or 'sample_tests_ok' not in row:
                raise ValueError('Expected completed public checks only')
            before[f'{mode}/{i}'] = _digest(row)
            drafts[mode] = _public(t, i, mode, run)
        else:
            if choose(t, drafts)[0] is not None:
                raise ValueError('Earlier mode still missing')
    return required, before


def recover(sample, run, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .week11 import PAUSED, atomic, pressure
    from .week11_decode import Decoder, DUTY

    def guard():
        reason = pressure(device, torch.cuda.memory_reserved() or None, root=ROOT)
        if reason:
            status('yielding', mode=FAST, reason=reason)
            raise SystemExit(PAUSED)

    indices, before = pending(sample, run)
    source = sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    backend = 'transformers_dynamic_sdpa'
    print('Direct purchases:', indices, 'previous public records:', len(before), flush=True)
    remaining = []
    for i in indices:
        if _path(FAST, i).exists():
            row = _row(FAST, i, sample[i], run)
            if row.get('decoder_sha256') != source:
                raise ValueError('Different decoder already used for direct purchases')
        else:
            remaining.append(i)
    if not remaining:
        return
    guard()
    path = ROOT/'weights'/CHECKPOINTS[MODES[FAST]][1]
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(21 * 2**30 / torch.cuda.get_device_properties(0).total_memory)

    class NativeDecoder(Decoder):
        # Keep the frozen prompt and sampler. Do not allocate the static cache,
        # capture a graph, or install grouped attention on this path.
        def __init__(self):
            self.thinking = False
            self.temperature, self.top_p = 0.7, 0.8
            self.draw = torch.zeros(1, device='cuda')
            self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                path, device_map={'': 0}, dtype=torch.bfloat16, local_files_only=True,
                attn_implementation='sdpa', use_safetensors=True,
            ).eval()
            eos = self.model.generation_config.eos_token_id
            self.eos = set(eos if isinstance(eos, list) else [eos])

        def steps(self, ids, draws, *, verify=False):
            cache = None
            prefix = ids
            for j in range(len(draws)):
                self.draw.copy_(draws[j:j+1])
                result = self.model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = result.past_key_values
                ids = self._sample(result.logits).view(1, 1)
                token = ids.item()
                similarity = None
                if verify:
                    expected = self.model(prefix, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                    similarity = torch.nn.functional.cosine_similarity(result.logits[0, -1].float(), expected, dim=0)
                    torch.testing.assert_close(similarity, expected.new_tensor(1.), atol=0.003, rtol=0)
                    if expected.max() - expected[token] > 0.5:
                        raise RuntimeError('Native cached greedy token diverged')
                    prefix = torch.cat((prefix, ids), dim=1)
                yield token, similarity

    status('loading', mode=FAST, backend=backend, scheduled=len(indices))
    decoder = NativeDecoder()
    checks = {}
    with torch.inference_mode():
        for i in indices:
            guard()
            start = time.perf_counter()
            draws = torch.zeros(4, device='cuda')
            checks[str(i)] = [float(sim) for _, sim in decoder.steps(decoder.prompt(sample[i]), draws, verify=True)]
            time.sleep((time.perf_counter()-start) * (1/DUTY-1))
        atomic(ROOT/'native.json', dict(run=run, backend=backend, decoder_sha256=source,
                                        prior=before, cosine=checks, atol=0.003, duty=DUTY))
        print('Native parity OK:', checks, flush=True)
        for i in remaining:
            guard()
            meta = _meta(FAST, sample[i], i, run)
            ids = decoder.prompt(sample[i])
            draws = torch.rand(meta['max_tokens'], device='cuda', generator=torch.Generator('cuda').manual_seed(meta['seed']))
            tokens = []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = block = heartbeat = time.perf_counter()
            slept = 0.
            status('decoding', mode=FAST, index=i, backend=backend)
            for token, _ in decoder.steps(ids, draws):
                tokens.append(token)
                stopped = token in decoder.eos
                if len(tokens) % 8 == 0 or stopped:
                    now = time.perf_counter()
                    time.sleep((now-block) * (1/DUTY-1))
                    slept += time.perf_counter()-now
                    if now-heartbeat >= 1:
                        guard()
                        heartbeat = now
                    block = time.perf_counter()
                if stopped:
                    break
            elapsed = time.perf_counter()-start
            atomic(_path(FAST,i), dict(meta, backend=backend, decoder_sha256=source,
                   output_tokens=len(tokens), prompt_tokens=ids.shape[1], reasoning_tokens=0,
                   finish_reason='stop' if stopped else 'length', seconds=elapsed-slept, wall_seconds=elapsed,
                   peak_vram_mib=torch.cuda.max_memory_reserved()/2**20,
                   answer=decoder.tokenizer.decode(tokens, skip_special_tokens=True)))
            status('decoded', mode=FAST, index=i, tokens=len(tokens), backend=backend)


def main():
    import msvcrt
    import psutil
    import pynvml as nv
    if (ROOT/'manifest.json').exists() or (ROOT/'sealed.json').exists():
        raise RuntimeError('Expected unsealed, isolated Pair100 directory')
    sample, run = load()
    if json.loads((ROOT/'preflight.json').read_text('utf8')) != dict(run=run, n=100):
        raise ValueError('Missing matching preflight')
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false', RAYON_NUM_THREADS='2')
    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(0)
    if '5090' not in nv.nvmlDeviceGetName(device):
        raise RuntimeError('Expected MCI RTX 5090')
    with (ROOT/'run.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        recover(sample, run, device)


if __name__ == '__main__':
    main()
