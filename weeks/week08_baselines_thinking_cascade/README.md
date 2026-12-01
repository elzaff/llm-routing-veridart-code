# Week 8: External Baselines, 7-Option Thinking Pilot (50×3×7), Coding Features, and Cascade

## Objective
Execute the four-stage Week 8 evaluation plan under two cost regimes (Modal self-hosted GPU vs Featherless API 2026-11-11) to benchmark external routers, diagnose the Oracle gap, test thinking modes, and measure real sample-test cascade overhead.

## Verified Results

### Stage 1 — External Competitors & Oracle Gap Decomposition (2,433 Tasks)
- **Task-Type Best (predicted):** **50.67%** (+0.62 pp vs 8B, 95% CI [-0.23, +1.43]), **-18.9% GPU cost** ($0.1593 vs $0.1964/1k).
- **External routers on identical folds (GPU):**
  - `AvengersPro` upstream (MiniLM + K-Means): **50.47%** ($0.1609/1k) — beat TF-IDF adapter (50.13%) and `RouterDC` (47.21%), still below Task-Type Best (50.67%).
  - `RouteLLM` MF (2-model `1.7B vs 8B`): APGR 0.553 (46.34% at $0.1544), beaten by our `router_lambda` (48.57% at $0.1104).
- **Critical Diagnostic — Oracle Gap Decomposition:** Total Oracle gap = **+10.80 pp** (50.05% -> 60.85%). Of this, **+10.18 pp (94.3%) lies WITHIN the same task type** (bug fixing +17.5 pp, code reasoning +11.4 pp). Prompt-only routers hit an information ceiling.
- **Featherless API (2026-11-11):** Always `Qwen3-8B` ($0.0780/1k) dominated due to inverted provider pricing.

### Stage 2 — 7-Option Thinking Grid Pilot (50 Tasks × 3 Runs = 1,050 Outputs)
- Enabling thinking (`16,384` tokens, `bfloat16`) lifted `Qwen3-8B` (L40S 48 GB) from **62.67% -> 80.00%** ($8.12/1k GPU) and `Qwen3-4B-original` from **50.67% -> 71.33%** ($4.77/1k GPU).
- Strong specialization: `1.7B-think` tied `8B-think` on code reasoning (90.0%) at 3× lower GPU cost; `8B-off` beat `8B-think` on data science (80.0% vs 73.3%) at 40× lower GPU cost.
- Negative finding: thinking truncation remained 7.3–9.3% (driven by algorithms), and default kNN routers failed the initial gate on 50 tasks.

### Stage 3 — Pre-Inference Coding-Feature Router
- **2,433 GPU:** LightGBM with coding features reached **50.65%** CV and improved LODO HumanEval+ from 77.79% -> **82.09%**.
- **50×3×7 GPU:** Ridge regression coding router maintained **80.00%** pass rate while cutting GPU cost **25.1%** ($6.08 vs $8.12, passed pilot gate) and up to **56.5%** ($3.53) at 79.33%.

### Stage 4 — Direct + Cascade & Modal CPU Sample-Test Cost
- **2,433 GPU:** Joint direct+cascade raised pass rate to **50.80%** (+0.75 pp) at **$0.1297/1k (-34.0% GPU saving)**, with 13.28% false accept rate.
- **Real sandbox measurement (300 samples on Modal CPU):** Sample-test P50 latency = **32.6 ms** (P95 181.1 ms); amortized CPU cost = **$0.0010 per 1,000 requests** (<0.8% of inference cost).

## Notes
- Total Week 8 Modal spend: **$18.28** across 8 free-credit profiles (~$68.08 remaining).
- All 33 unit tests passed.

## Artifacts
- `Rencana_Week_8_Router_Coding_dan_Anggaran.md`
- `Laporan_Week_8.md`
- `Update_LLM_Routing_Week8.docx`
- `Naskah_Presentasi_Week_8.md`
- `results/` (Stage 1, Stage 2 `50x3x7`, Stage 3, Stage 4 CSVs + charts)

## Plan for Next Week (Week 9–10)
1. **Literature & SOTA Pre-Routers (Kaggle CPU $0):** Survey 100+ routers; implement AST-enhanced `IRT-Router`, `FLARE`, `EquiRouter` (anti-RCI), and `CP-Router`.
2. **Break the 94.3% Within-Type Ceiling — VeriDART-Code (Kaggle CPU $0):** Combine public sample tests, leak-free DS-1000 dry-run execution, cyclic 2-draft **DART** agreement, conformal post-draft verifier, and unified action policy (`direct`, `cas1`, `dart2`, `No-Think -> Think`, `cas3`). Report CRUXEval-I inverse-exec ablation strictly separately.
3. **Expand Thinking Grid 50 -> 200 Tasks (Modal GPU):** Generate +150 disjoint stratified tasks × 3 runs × 7 options (+3,150 outputs) under frozen Week 8 protocol -> 4,200 outputs total.
4. **Proportional API Sensitivity & Live Service:** Evaluate Featherless literal vs `1x/3x/10x` and `1x/5x/20x` market scaling; wire live VeriDART escalation and `/metrics` into `pipeline/service.py`.
