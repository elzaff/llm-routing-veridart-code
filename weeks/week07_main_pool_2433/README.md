# Week 7: Main Balanced Pool (2,433 Tasks × 3 Models × 5 Runs = 36,495 Outputs)

## Objective
Construct the publication-scale non-thinking benchmark matrix (`runs/kurnia_modal/main`) with <3% truncation, clean leakage filtering, Qwen3-4B version control, and request-level latency profiling.

## Verified Results
- **Dataset scale & integrity:** **2,433 verified tasks** across 7 coding benchmarks (540 function writing, 160 bug fixing, 800 code reasoning, 800 data science, 133 LiveCodeBench algorithms); 4 tasks with full-test leakage in prompts removed; `StratifiedGroupKFold` enforced on parent problem IDs.
- **Zero-truncation-bias protocol (`max_tokens=8,192`, model-card sampling):** Truncation dropped below **1.4%** across all 3 models (`1.7B` 0.81%, `4B-Instruct-2507` 1.31%, `8B` 0.62%).
- **36,495 verified generations:**
  - `Qwen3-8B`: **50.05%** ($0.1964/1k GPU)
  - `Qwen3-4B-Instruct-2507`: **43.45%** ($0.1959/1k GPU — nearly equal GPU cost to 8B due to 3.4× longer outputs: 364 vs 107 tokens)
  - `Qwen3-1.7B`: **30.10%** ($0.0383/1k GPU)
- **Initial routing check:** `router_tuned` reached **49.93%** (-18% GPU cost vs 8B).
- **4B version control:** `Qwen3-4B-Instruct-2507` outperformed base `Qwen3-4B-original` by **+7.28 pp** on balanced subset.
- **Request-level latency (100 req/model on A10G):** Measured real P50/P95 request latency separately from offline batch throughput.

## Notes
- Featherless API pricing snapshot (2026-11-11) revealed inverted per-token pricing (8B cheaper per token than 1.7B and 4B), motivating explicit GPU vs API separation in Week 8.
- Full walkthrough in [`Week_6_ke_Week_7_Penjelasan_Progres.md`](Week_6_ke_Week_7_Penjelasan_Progres.md), [`Update_LLM_Routing_Week7.docx`](Update_LLM_Routing_Week7.docx), and [`Naskah_Presentasi.md`](Naskah_Presentasi.md).

## Artifacts
- `Week_6_ke_Week_7_Penjelasan_Progres.md`
- `Update_LLM_Routing_Week7.docx`
- `Naskah_Presentasi.md`
- `results/` (canonical summary CSVs from `runs/kurnia_modal/main`)

## Plan for Next Week (Week 8)
1. **Stage 1:** Evaluate external SOTA baselines (`AvengersPro` upstream MiniLM+KMeans, `RouterDC`, `RouteLLM` Matrix Factorization) on the exact same 2,433-task folds, and decompose the Oracle gap (between-type vs within-type).
2. **Stage 2:** Build a controlled **7-option thinking-mode grid** (`50 tasks × 3 runs × 7 options = 1,050 outputs`) at `16,384` thinking tokens (`8B-think` on L40S 48 GB).
3. **Stage 3:** Build a pre-inference coding-feature router (LightGBM & Ridge) with LODO & temporal LiveCodeBench splits.
4. **Stage 4:** Simulate direct+cascade routing with real Modal CPU sample-test latency & cost measurement.
