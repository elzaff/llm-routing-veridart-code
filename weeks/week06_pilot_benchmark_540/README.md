# Week 6: First Real Multi-Benchmark Pilot (300 Tasks) & Truncation Audit (774 Tasks)

## Objective
Run the first end-to-end execution-labeled pilot on real self-hosted LLMs (`Qwen3-1.7B`, `Qwen3-4B-Instruct-2507`, `Qwen3-8B`, `Phi-4-mini`) on Modal A10G, and diagnose truncation & cost-modeling distortions on `runs/full2` (774 tasks × 5 models × 5 runs).

## Verified Results

### 1. Pilot Benchmark (`runs/pilot`, 300 tasks × 4 models × 3 runs = 3,600 outputs, A10G)

| Model | Bug Fixing | Code Reasoning | Data Science | Function Writing | Overall | GPU $/1k |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 21.8% | 23.1% | 15.1% | 56.9% | 29.2% | $0.0126 |
| Phi-4-mini | 19.1% | 34.7% | 22.7% | 56.4% | 33.2% | $0.0349 |
| Qwen3-4B-Instruct-2507 | 56.4% | 25.3% | 36.4% | **76.0%** | 48.6% | $0.0266 |
| Qwen3-8B | **59.1%** | **45.3%** | **39.1%** | 69.8% | **53.3%** | $0.0270 |

- **Stochastic variance confirmed:** 6.6% of task-model pairs had mixed pass/fail outcomes across 3 runs even at `temperature=0.2`, proving single-run labels are noisy.
- **Dominated model exposed:** `Phi-4-mini` was strictly dominated (costlier than 8B, far lower pass rate).
- **Initial router (`tau=0.75`):** 50.4% pass rate at $0.0230/1k (-15% cost vs 8B), still below Task-Type Best (51.7%) and far below Oracle (64.7%).

### 2. Truncation Audit (`runs/full2`, 774 tasks × 5 models × 5 runs = 19,350 outputs)
- At `max_tokens=1,024–3,072`, algorithm truncation reached **49.7% on Qwen3.8-27B** and **31.3% on Qwen3-4B** (truncated outputs almost always failed full tests).
- Early 50-task thinking smoke test showed massive accuracy jump when enabling thinking mode (`8B`: 44% -> 64%; `27B`: 52% -> 68%), but 8,192 tokens was still tight for thinking chains.

## Notes
- Modal spend for pilot day: **$0.87** (including $0.31 lost to disconnect).
- Full details in [`Laporan_Pilot_2026-10-30.md`](Laporan_Pilot_2026-10-30.md) and [`Update_LLM_Routing_Week6.docx`](Update_LLM_Routing_Week6.docx).

## Artifacts
- `Laporan_Pilot_2026-10-30.md`
- `Update_LLM_Routing_Week6.docx`
- `results/` (summary CSVs mirrored from `runs/pilot/`)

## Plan for Next Week (Week 7)
1. Scale the clean dataset to a balanced **2,433 verified tasks** (capping overrepresented reasoning tasks, removing 4 leakage tasks whose full tests appeared in prompts).
2. Run **2,433 tasks × 3 Qwen3 non-thinking models × 5 runs = 36,495 outputs** with official model-card sampling (`max_tokens=8,192`) to drive truncation under 3%.
3. Run Qwen3-4B version control (`4B-original` vs `4B-Instruct-2507`), request-level P50/P95 latency probes, and updated public API cost views.
