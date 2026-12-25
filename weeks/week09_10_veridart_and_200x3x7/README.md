# Week 9 & Week 10: VeriDART-Code SOTA, 200×3×7 Thinking Grid Expansion, and API Sensitivity

> **Historical results.** The [Week 12 audit](../week12_lightweight_routing/Rencana_Week_12_VeriDART_V2.md) found that the old DS-1000 setup extractor recovered context for only 5/40 pilot problems. The dry-run results below do not establish valid verification for the other 35. See the [Week 11–12 update](../../docs/Update_Week_11_12.md) for the revised protocol.

## Objective
1. Break the 94.3% within-task-type Oracle gap ceiling diagnosed in Week 8 by introducing **VeriDART-Code** (*Verified Draft-Agreement & Thinking-Budget Coding Router*) benchmarked against 4 SOTA pre-inference routers (`IRT-Router`, `FLARE`, `EquiRouter`, `CP-Router`) synthesized from a 114-system literature survey.
2. Expand the 7-option thinking-budget grid 4× from `50×3×7` to **`200×3×7` (4,200 verified outputs)** on Modal GPU (`bfloat16`, frozen Week 8 protocol).
3. Quantify API pricing sensitivity (literal Featherless 2026-11-11 vs proportional `1x/3x/10x` and `1x/5x/20x` market scaling) on Kaggle CPU ($0).
4. Upgrade the live OpenAI-compatible router service (`pipeline/service.py`) with multi-turn forwarding, live `cascade` / `dart` loops, and `/metrics` telemetry, verified by **69/69 passing unit tests**.

---

## Verified Results

### 1. Main Pool: 2,433 Tasks × 3 Non-Thinking Models (36,495 Outputs, Full DS-1000 Dry-Run)

| Family | Policy / Router (GPU Self-Hosted) | Pass Rate | GPU $/1k | Saving vs 8B | Delta vs 8B [95% CI] | Oracle Closed | Gate Pass | RCI / Esc & FA |
|---|---|---:|---:|---:|---|---:|:---:|---|
| Fixed | Always Qwen3-8B (strongest) | 50.05% | $0.1964 | 0.0% | Reference | 0.0% | No | RCI 84.5% |
| Baseline | Task-Type Best | 50.67% | $0.1593 | +18.9% | +0.62 pp [-0.23, +1.43] | 5.71% | Yes | RCI 76.5% |
| Week 8 | Cascade Joint Lambda | 50.80% | $0.1297 | +34.0% | +0.75 pp | 6.94% | Yes | FA 13.28% |
| Pre-Router W9 | IRT-Router (`g=0`) | 50.32% | $0.1603 | +18.4% | +0.26 pp [-0.61, +1.12] | 2.44% | Yes | RCI 77.6% |
| Pre-Router W9 | FLARE-Router (`g=0` / `g=0.1`) | 50.28% / 49.37% | $0.164 / $0.096 | +16.5% / +51.3% | +0.22 / -0.68 pp | 2.1% / -6.3% | Yes / No | RCI 75.9% / 70.4% |
| Pre-Router W9 | CP-Router (`g=0`) / EquiRouter (`g=0.1`) | 49.57% / 46.70% | $0.146 / $0.076 | +25.9% / +61.5% | -0.48 / -3.35 pp | -4.5% / -31.1% | No | RCI 70.7% / 56.0% |
| **VeriDART Pure** | **`veridart_pure_g0.02`** | **52.12%** | **$0.1528** | **+22.2%** | **+2.07 pp [+1.22, +2.98]** | **19.18%** | **Yes** | Esc 37.7% / FA 16.2% |
| **VeriDART Pure** | **`veridart_pure_g0.05`** | **51.53%** | **$0.1112** | **+43.4%** | **+1.48 pp [+0.58, +2.43]** | **13.70%** | **Yes** | Esc 27.8% / FA 16.3% |
| **VeriDART Pure** | **`veridart_pure_g0.2`** | **50.91%** | **$0.0990** | **+49.6%** | +0.85 pp [-0.18, +1.95] | 7.91% | **Yes** | Esc 16.7% / FA **12.9%** |
| Separate Ablation | `veridart_with_cruxi_inv_g0.02` | 53.87% | $0.1530 | +22.1% | +3.81 pp [+2.79, +4.88] | 35.31% | Yes | Esc 50.9% / FA 14.3% |
| Separate Ablation | `veridart_with_cruxi_inv_g0.05` | 53.33% | $0.1123 | +42.8% | +3.27 pp [+2.25, +4.39] | 30.29% | Yes | Esc 45.9% / FA 13.6% |
| Upper Bound | Oracle (all 3 models) | 60.85% | $0.0498 | +74.6% | +10.80 pp [+9.61, +11.90] | 100.0% | Yes | RCI 0.0% |

- **Within-type gains (`veridart_pure_g0.02`):** `bug_fixing` jumped **61.50% -> 71.75%** (+10.25 pp, FA 10.38%); `function_writing` jumped **73.85% -> 79.48%** (+5.63 pp over 8B, FA 13.51%).
- **7-Dataset LODO (`g=0.05`):** `veridart_pure_g0.05` achieved **48.20%** micro mean (79.39% HumanEval+, 76.34% MBPP+, 35.34% LiveCodeBench; ablation **49.08%**), beating all 4 pre-routers (`CP` 48.18%, `FLARE` 47.49%, `IRT` 45.95%, `EquiRouter` 44.52%).

![2,433-Task Pareto Frontier](figures/fig1_2433_pareto.png)
![Oracle Gap Closure](figures/fig2_oracle_closure.png)

### 2. Thinking-Budget 7-Option Grid: 200 Stratified Tasks × 3 Runs × 7 Options (4,200 Outputs)

| Model Option (600 samples/model) | Overall | Algorithm | Bug Fix | Reasoning | Data Sci | Function | Trunc % | GPU $/1k | Balanced API `1x/3x/10x` $/1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 31.83% | 25.0% | 30.8% | 26.7% | 20.8% | 55.8% | 3.17% | $0.1915 | $0.0707 |
| Qwen3-4B-original | 44.00% | 36.7% | 55.8% | 33.3% | 33.3% | 60.8% | 2.17% | $0.3057 | $0.1862 |
| Qwen3-4B-Instruct-2507 | 48.67% | 42.5% | 55.8% | 35.8% | 40.0% | 69.2% | 3.17% | $0.4527 | $0.3153 |
| Qwen3-8B | 51.83% | 34.2% | 63.3% | 46.7% | 51.7% | 63.3% | 2.67% | $0.9120 | $0.6148 |
| Qwen3-1.7B (thinking) | 47.00% | 40.0% | 38.3% | 80.0% | 15.0% | 61.7% | 10.50% | $3.4631 | $0.8522 |
| Qwen3-4B-original (thinking) | 69.33% | 60.0% | 72.5% | **84.2%** | 55.0% | **75.0%** | 8.83% | $4.9622 | $2.1037 |
| **Qwen3-8B (thinking, L40S)** | **74.50%** | **60.8%** | **85.0%** | 83.3% | **69.2%** | 74.2% | 7.33% | $5.8070 | $6.9056 |

| Pricing Regime (200×3×7) | Always 8B-Think | Task-Type Best | CP-Router (`g=0`) | VeriDART Pure (Quality) | VeriDART Pure (Cost) | Separate CRUX-I Ablation |
|---|---|---|---|---|---|---|
| **Balanced API `1x/3x/10x` (Primary)** | 74.50% ($6.91) | 73.17% ($5.06, +26.8%) | 73.67% ($4.61, +33.2%) | **76.33%** ($5.41, **+21.7%, Gate Pass**) | **74.67%** ($3.56, **+48.5%**) | 75.33% ($3.47, +49.8%) |
| **Steep API `1x/5x/20x`** | 74.50% ($11.05) | 73.17% ($7.89, +28.6%) | 73.67% ($7.17, +35.1%) | **75.83%** ($8.28, +25.1%) | **75.17%** ($5.22, **+52.8%**) | 75.67% ($6.39, +42.2%) |
| **GPU Self-Hosted (A10/L40S)** | 74.50% ($5.81) | 73.17% ($5.40, +7.0%) | 73.67% ($4.93, +15.1%) | **75.50%** ($6.79, 15.0% Oracle) | **74.33%** ($4.91, +15.4%) | 74.50% ($4.84, +16.6%) |
| *Legacy Anomaly: Featherless 11 Nov* | 74.50% ($2.09) | 73.17% ($2.67, -28.2%) | 73.67% ($2.84, -36.4%) | 76.00% ($2.02, +3.3%) | 72.50% ($1.70, +18.5%) | 75.83% ($1.80, +13.7%, Gate Pass) |

![200x3x7 Thinking Grid Pareto](figures/fig3_200x3x7_pareto.png)
![API Pricing Sensitivity](figures/fig4_api_sensitivity.png)

---

## Engineering & Scientific Notes
1. **Why GPU savings (+15–22%) are narrower than proportional API savings (+48–53%) on `200×3×7`:** On Modal, `qwen3-4b-original-think` ran on A10 ($4.96/1k, 85.5% of `8b-think` on L40S $5.81/1k) due to lower per-GPU throughput, whereas proportional API pricing prices 4B at 3.3×–4× less than 8B.
2. **Ablation proof (v3 vs v4):** Removing thinking-to-thinking cascades (`4b-orig-think -> 8b-think`) and shrinking per-task AST residuals from 0.6 to 0.16 caused `false_accept_rate` to spike from **13–15% to 25–29%** and dropped GPU pass rate by **-3.2 pp** (`75.50% -> 72.33%`). All reported numbers use the unified v3 algorithm identically across both pools.
3. **DS-1000 leak-free dry-run:** On `200×3×7`, running DS-1000 prompt setup + candidate code (zero hidden assertions) achieved **0.00% false accept** and pushed `data_science` from 69.17% (8B-think) to **71.67%**.
4. **Compute cost audit:** All CPU training/evaluation ran on Kaggle CPU (**$0.00**); Modal GPU expansion (+150 tasks × 3 × 7 across 7 free-credit profiles) estimated at **$14.50–$16.50** from ~$68.08 remaining free credits.
5. **Online service & test coverage:** `pipeline/service.py` updated with multi-turn forwarding, live `cascade`/`dart` escalation, and `GET /metrics`; full test suite verified at **69 passed (0 failed)**.

## Artifacts in This Folder
- [`Laporan_Week_9_10.md`](Laporan_Week_9_10.md) — full Indonesian technical report
- [`Update_LLM_Routing_Week9_Week10.docx`](Update_LLM_Routing_Week9_Week10.docx) — Word update report with 4 embedded 200-DPI figures
- [`results/`](results/) — verified CSV leaderboards & model-by-type tables for both `2,433` and `200×3×7`
- [`figures/`](figures/) — 4 publication-grade 200-DPI PNG figures

## Subsequent experiments
[Week 11: token budgets](../week11_thinking_budget/README.md) · [Week 12: routing and tools](../week12_lightweight_routing/README.md) · [Validation plan](../next_week_publication_plan.md)
