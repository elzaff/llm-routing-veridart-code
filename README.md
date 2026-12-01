# VeriDART-Code: Execution-Verified LLM Routing for Software Engineering

[![Tests](https://img.shields.io/badge/pytest-69%20passed-brightgreen)](#reproducibility--quickstart)
[![Datasets](https://img.shields.io/badge/benchmarks-7%20coding%20datasets-blue)](#experimental-benchmarks)
[![Evaluation](https://img.shields.io/badge/outputs-40%2C695%20verified%20runs-orange)](#headline-results)

An empirical study and reproducible routing harness for **cost-efficient LLM routing on software engineering tasks** using **repeated full-test execution labels** (no LLM-as-a-judge), **realistic self-hosted GPU and API cost accounting**, and **VeriDART-Code** (*Verified Draft-Agreement & Thinking-Budget Coding Router*).

> **Research chronology:** Every weekly milestone from **Week 3 to Week 10** is segmented under [`weeks/`](weeks/README.md) with verified CSV results, figures, research notes, Word reports, presentation scripts, and explicit next-week plans.

---

## Key Contributions

1. **Leak-Free Execution Benchmark Matrix (40,695 Verified Generations):**
   - **Main Non-Thinking Pool (2,433 tasks × 3 models × 5 stochastic runs = 36,495 outputs):** 7 benchmarks across 5 task types (*function writing*, *bug fixing*, *code reasoning*, *data science*, *algorithm*), unified prompt template, `StratifiedGroupKFold` 5-fold CV, 7-dataset Leave-One-Dataset-Out (LODO), and temporal LiveCodeBench split.
   - **Thinking-Budget 7-Option Grid (200 stratified tasks × 3 runs × 7 options = 4,200 outputs):** `Qwen3-{1.7B, 4B-original, 8B}` in both *thinking-off* (`8,192` tokens) and *thinking-on* (`16,384` tokens) modes plus `Qwen3-4B-Instruct-2507`, executed in `bfloat16` on Modal A10 / L40S GPUs.
2. **Oracle Gap Diagnosis & 114-Router Literature Synthesis:**
   - Demonstrates empirically that **94.3% of the Oracle quality gap** (+10.18 of +10.80 pp on 2,433 tasks) lies *within* the same task type, explaining why prompt-only pre-inference routers (`AvengersPro`, `RouterDC`, `RouteLLM`, `IRT-Router`, `FLARE`, `EquiRouter`, `CP-Router`) saturate near task-type priors.
3. **VeriDART-Code (Verified Draft-Agreement & Thinking-Budget Router):**
   - Combines pre-inference Python AST complexity features, official public sample tests, leak-free **DS-1000 dry-run execution verification**, cyclic **2-draft DART agreement** (literal match on CRUXEval; AST dump + token Jaccard on code), conformal **Post-Draft Verifier**, and a unified action policy (`direct`, `cas1`, `dart2`, same-family `No-Think -> Think`, `cas3`).
   - Strictly separates pure-LLM verification (`veridart_pure`) from deterministic CRUXEval-I inverse-execution ablation (`veridart_with_cruxi_inv`).
4. **Realistic Pricing (Self-Hosted GPU & Balanced Monotonic API):**
   - Evaluates **Modal self-hosted GPU** (batch GPU-seconds allocated by output tokens) alongside **Balanced Monotonic API pricing** (`pipeline/configs/models_balanced_api.yaml`, strictly scaling with parameter size: `1.7B` $0.05/$0.15, `4B` $0.15/$0.45, `8B` $0.50/$1.50 per 1M input/output tokens, calibrated to DashScope/OpenRouter tiers) plus a steep `1x/5x/20x` sensitivity tier. (The inverted Featherless 2026-11-11 catalog where 1.7B/4B cost more than 8B is retained only as a legacy anomaly reference.)
5. **Production-Style Online Service:**
   - OpenAI-compatible router service (`pipeline/service.py`) with multi-turn chat history forwarding, live online `cascade` / `dart` verification-escalation loops on `POST /v1/chat/completions`, OpenTelemetry GenAI logging, and `GET /metrics` telemetry.

---

## Headline Results

### 1. Main Pool: 2,433 Tasks × 3 Non-Thinking Models (36,495 Outputs, GPU Self-Hosted)

| Family | Policy / Router | Pass Rate | GPU $/1k | Saving vs 8B | Delta vs 8B [95% CI] | Oracle Gap Closed | Gate Pass* |
|---|---|---:|---:|---:|---|---:|:---:|
| Fixed | Always Qwen3-1.7B | 30.10% | $0.0383 | +80.5% | -19.95 pp [-21.85, -17.96] | -184.7% | No |
| Fixed | Always Qwen3-4B-Instruct | 43.45% | $0.1959 | +0.3% | -6.60 pp [-8.48, -4.78] | -61.1% | No |
| Fixed | Always Qwen3-8B (strongest) | 50.05% | $0.1964 | 0.0% | Reference | 0.0% | No |
| Baseline | Task-Type Best | 50.67% | $0.1593 | +18.9% | +0.62 pp [-0.23, +1.43] | 5.71% | Yes |
| External (W8) | AvengersPro upstream (MiniLM) | 50.47% | $0.1609 | +18.1% | +0.42 pp [-0.44, +1.28] | 3.89% | Yes |
| Week 8 | Cascade Joint Lambda (GPU) | 50.80% | $0.1297 | +34.0% | +0.75 pp | 6.94% | Yes |
| Pre-Router (W9) | IRT-Router (`g=0`) / FLARE (`g=0`) | 50.32% / 50.28% | $0.160 / $0.164 | +18.4% / +16.5% | +0.26 / +0.22 pp | 2.4% / 2.1% | Yes |
| Pre-Router (W9) | EquiRouter (`g=0.1`, RCI 56.0%) | 46.70% | $0.0756 | +61.5% | -3.35 pp [-4.83, -1.90] | -31.1% | No |
| **VeriDART Pure** | **`veridart_pure_g0.02`** | **52.12%** | **$0.1528** | **+22.2%** | **+2.07 pp [+1.22, +2.98]** | **19.18%** | **Yes** |
| **VeriDART Pure** | **`veridart_pure_g0.05`** | **51.53%** | **$0.1112** | **+43.4%** | **+1.48 pp [+0.58, +2.43]** | **13.70%** | **Yes** |
| **VeriDART Pure** | **`veridart_pure_g0.2`** (FA 12.87%) | **50.91%** | **$0.0990** | **+49.6%** | +0.85 pp [-0.18, +1.95] | 7.91% | **Yes** |
| Separate Ablation | `veridart_with_cruxi_inv_g0.02` | 53.87% | $0.1530 | +22.1% | +3.81 pp [+2.79, +4.88] | 35.31% | Yes |
| Upper Bound | Oracle (all 3 models) | 60.85% | $0.0498 | +74.6% | +10.80 pp [+9.61, +11.90] | 100.0% | Yes |

*Strict quality-cost gate: cost saving >= 10% AND paired cluster-bootstrap 95% CI lower bound >= -1.0 pp vs strongest single model.*

![2,433-Task Pareto Frontier](weeks/week09_10_veridart_and_200x3x7/figures/fig1_2433_pareto.png)

### 2. Balanced Monotonic API Pricing (`1x / 3x / 10x`, Primary API Tier)

Configured in [`pipeline/configs/models_balanced_api.yaml`](pipeline/configs/models_balanced_api.yaml) so larger parameter models strictly cost more per token (`1.7B`: $0.05/$0.15, `4B`: $0.15/$0.45, `8B`: $0.50/$1.50 per 1M in/out tokens; thinking tokens billed at the base output rate):

| Pool & Pricing Tier | Always Strongest | Task-Type Best | Best Pre-Router | VeriDART Pure (Quality) | VeriDART Pure (Cost) | Oracle |
|---|---|---|---|---|---|---|
| **2,433 Pool — Balanced API `1x/3x/10x`** | 50.05% ($0.2861) | 50.67% ($0.2343, +18.1%) | 50.32% ($0.2367, +17.3%) | **52.13%** ($0.2476, **+13.4%, Gate Pass**) | **51.43%** ($0.1825, **+36.2%, Gate Pass**) | 60.85% ($0.0723) |
| **2,433 Pool — Steep API `1x/5x/20x`** | 50.05% ($0.4578) | 50.67% ($0.3506, +23.4%) | 50.32% ($0.3574, +21.9%) | **52.10%** ($0.3696, **+19.3%, Gate Pass**) | **51.59%** ($0.2787, **+39.1%, Gate Pass**) | 60.85% ($0.0944) |
| **200×3×7 Grid — Balanced API `1x/3x/10x`** | 74.50% ($6.91) | 73.17% ($5.06, +26.8%) | 73.67% ($4.61, +33.2%) | **76.33%** ($5.41, **+21.7%, Gate Pass**) | **74.67%** ($3.56, **+48.5%**) | 81.17% ($1.26) |
| **200×3×7 Grid — Steep API `1x/5x/20x`** | 74.50% ($11.05) | 73.17% ($7.89, +28.6%) | 73.67% ($7.17, +35.1%) | **75.83%** ($8.28, +25.1%) | **75.17%** ($5.22, **+52.8%**) | 81.17% ($1.90) |
| **200×3×7 Grid — GPU Self-Hosted (A10/L40S)** | 74.50% ($5.81) | 73.17% ($5.40, +7.0%) | 73.67% ($4.93, +15.1%) | **75.50%** ($6.79, 15.0% Oracle) | **74.33%** ($4.91, +15.4%) | 81.17% ($1.51) |

*Historical note: the legacy Featherless 2026-11-11 catalog priced 1.7B/4B higher than 8B; full inverted-catalog comparison numbers remain archived in `weeks/week09_10_veridart_and_200x3x7/results/`.*

![200x3x7 Thinking Grid Pareto](weeks/week09_10_veridart_and_200x3x7/figures/fig3_200x3x7_pareto.png)

---

## Repository Structure

```text
.
├── README.md                                  # Master overview, headline results, quickstart
├── CITATION.cff                               # Publication citation metadata
├── requirements.txt                           # Python dependencies
├── pipeline/                                  # Reproducible routing & evaluation package
│   ├── adapters.py, datasets.py, execution.py # 7-benchmark loader & sandboxed test runner
│   ├── cost.py, modal_batch.py, modal_exec.py # Realistic GPU-sec & API token cost accounting
│   ├── router.py, evaluate.py, service.py     # Core router, nested CV, OpenAI-compatible API
│   ├── week8_stage1..4.py                     # Week 8 baselines, 7-option pilot, coding router, cascade
│   ├── week9_pre_routers.py                   # AST features, IRT, FLARE, EquiRouter, CP-Router, RCI
│   ├── week9_veridart.py                      # VeriDART-Code (DART + DS-1000 dryrun + conformal gate)
│   ├── week10_eval_thinking.py                # Unified leaderboard & proportional API sensitivity
│   ├── build_week8_docx.py, build_week9_10_docx.py
│   ├── configs/                               # Experiment & model pool YAML templates
│   └── tests/                                 # 10 unit test modules (69 passing tests)
├── weeks/                                     # Chronological research log (Results + Notes + Next-Week Plan)
│   ├── README.md                              # Week 3 -> Week 10 master timeline table
│   ├── week03_literature_and_proposal/        # Literature review & problem framing
│   ├── week04_05_prototype_and_calibration/   # Initial prototype, calibration, mentor feedback
│   ├── week06_pilot_benchmark_540/            # First real 300-task pilot & truncation audit
│   ├── week07_main_pool_2433/                 # 2,433-task x 3-model x 5-run main collection
│   ├── week08_baselines_thinking_cascade/     # External baselines, 50x3x7 thinking grid, cascade
│   ├── week09_10_veridart_and_200x3x7/        # VeriDART-Code SOTA, 200x3x7 expansion, figures & CSVs
│   └── next_week_publication_plan.md          # Week 11+ publication roadmap (arXiv / venue submission)
├── docs/                                      # Proposal, methodology draft, bibliography, 114-router survey
├── data/                                      # Benchmark download scripts (raw files gitignored)
├── scripts/                                   # Kaggle CPU notebook builders & repo maintenance scripts
├── archive/legacy_prototype/                  # Archived Week 4-5 demo (not used for paper claims)
└── runs/                                      # Local full experiment artifacts (raw/ & *.jsonl gitignored)
```

---

## Experimental Benchmarks

| Task Type | Benchmarks | Main Pool (2,433) | Thinking Grid (200) | Sample Test Signal |
|---|---|---:|---:|---|
| Function Writing | HumanEval+, MBPP+ | 540 | 40 | Public doctests / example asserts |
| Bug Fixing | HumanEvalFix (Python) | 160 | 40 | Public `example_test` |
| Code Reasoning | CRUXEval-O, CRUXEval-I | 800 | 40 | Format check (+ DART 2-draft agreement) |
| Data Science | DS-1000 | 800 | 40 | Leak-free setup + candidate dry-run |
| Algorithm | LiveCodeBench | 133 | 40 | Public I/O examples |

All duplicate or sibling tasks (e.g., `humaneval_plus/N` & `humanevalfix/N`, `cruxeval_o/N` & `cruxeval_i/N`, DS-1000 perturbations) share a `metadata.group` key enforced by `StratifiedGroupKFold` and Leave-One-Dataset-Out splits to prevent data leakage.

---

## Reproducibility & Quickstart

```powershell
# 1. Install dependencies & verify all 69 unit tests
python -m pip install -r requirements.txt
python -m pytest pipeline/tests/test_adapters.py pipeline/tests/test_cost.py pipeline/tests/test_datasets.py pipeline/tests/test_evaluate.py pipeline/tests/test_execution.py pipeline/tests/test_prompts.py pipeline/tests/test_router.py pipeline/tests/test_service.py pipeline/tests/test_week9_routers.py pipeline/tests/test_week10_service.py -q

# 2. Run synthetic end-to-end smoke test (no GPU or API key required)
python -m pipeline.cli demo --output runs/demo --repeats 3

# 3. Reproduce Week 9-10 leaderboards & charts from saved runs (run on Kaggle CPU or multi-core Linux)
python -m pipeline.week10_eval_thinking `
  --gpu-dir runs/week9/pilot_200x3x7 `
  --api-dir runs/week9/pilot_200x3x7_api_featherless_2026-11-11 `
  --out-dir runs/week10/eval_200x3x7 `
  --run-dryrun --run-cruxi-ablation

# 4. Launch OpenAI-compatible online router service with live VeriDART escalation & /metrics
python -m pipeline.cli serve `
  --aggregate runs/kurnia_modal/main/aggregate.csv `
  --models pipeline/configs/models.example.yaml `
  --config pipeline/configs/experiment.example.yaml `
  --port 8000
```

> **Security & credentials:** API keys are read strictly from environment variables (`OPENAI_API_KEY`, `VLLM_API_KEY`). Never commit `.env`, `.modal.toml`, or Kaggle tokens.

---

## Weekly Research Navigation

See [`weeks/README.md`](weeks/README.md) for the complete chronological index from Week 3 to Week 10 and [`weeks/next_week_publication_plan.md`](weeks/next_week_publication_plan.md) for the Week 11+ publication roadmap.
