# VeriDART-Code: Execution-Verified LLM Routing for Software Engineering

[![Tests](https://img.shields.io/badge/tests-pytest-brightgreen)](#reproducibility--quickstart)
[![Datasets](https://img.shields.io/badge/benchmarks-7%20coding%20datasets-blue)](#experimental-benchmarks)
[![Evaluation](https://img.shields.io/badge/Week%207–10-40%2C695%20outputs-orange)](#headline-results)

An empirical study and reproducible routing harness for **cost-efficient LLM routing on software engineering tasks** using **repeated full-test execution labels** (no LLM-as-a-judge), **realistic self-hosted GPU and API cost accounting**, and **VeriDART-Code** (*Verified Draft-Agreement & Thinking-Budget Coding Router*).

> **Indonesian reports** · [Research log](weeks/README.md)
>
> - Week 11: Thinking budgets · [Markdown](docs/Update_Week_11.md) · [Word](weeks/week11_thinking_budget/Update_LLM_Routing_Week11.docx)
> - Week 12: Routing and tool assistance · [Markdown](docs/Update_Week_12.md) · [Word](weeks/week12_lightweight_routing/Update_LLM_Routing_Week12.docx)
> - Week 13: Adaptive recovery · [Markdown](docs/Update_Week_13.md) · [Word](weeks/week13_adaptive_routing/Update_LLM_Routing_Week13.docx)
> - Week 14: Failure-aware routing · [Markdown](docs/Update_Week_14.md) · [Word](weeks/week14_failure_routing/Update_LLM_Routing_Week14.docx)
> - Week 15: Pure routing · [Markdown](docs/Update_Week_15.md) · [Word](weeks/week15_pure_routing/Update_LLM_Routing_Week15.docx)
>
> **The pilot measures final answers, not routing decisions in isolation.** Week 14 allowed local tools and a specialist (521/600). Week 15 Adaptive selected unmodified Qwen answers (484/600). Both replayed previously inspected data; neither result measures live service performance.

---

## Key Contributions

1. **Execution benchmark through Week 10 (40,695 generations):**
   - **Main Non-Thinking Pool (2,433 tasks × 3 models × 5 stochastic runs = 36,495 outputs):** 7 benchmarks across 5 task types (*function writing*, *bug fixing*, *code reasoning*, *data science*, *algorithm*), unified prompt template, `StratifiedGroupKFold` 5-fold CV, 7-dataset Leave-One-Dataset-Out (LODO), and temporal LiveCodeBench split.
   - **Thinking-Budget 7-Option Grid (200 stratified tasks × 3 runs × 7 options = 4,200 outputs):** `Qwen3-{1.7B, 4B-original, 8B}` in both *thinking-off* (`8,192` tokens) and *thinking-on* (`16,384` tokens) modes plus `Qwen3-4B-Instruct-2507`, executed in `bfloat16` on Modal A10 / L40S GPUs.
2. **Oracle Gap Diagnosis & 114-Router Literature Synthesis:**
   - Demonstrates empirically that **94.3% of the Oracle quality gap** (+10.18 of +10.80 pp on 2,433 tasks) lies *within* the same task type, explaining why prompt-only pre-inference routers (`AvengersPro`, `RouterDC`, `RouteLLM`, `IRT-Router`, `FLARE`, `EquiRouter`, `CP-Router`) saturate near task-type priors.
3. **VeriDART-Code (Verified Draft-Agreement & Thinking-Budget Router):**
   - The historical policy used prompt features, sample tests, DS-1000 dry runs, two-draft agreement and a calibrated verifier. The [Week 12 audit](weeks/week12_lightweight_routing/Rencana_Week_12_VeriDART_V2.md) found that the setup extractor recovered context for only 5 of 40 DS-1000 pilot tasks. The new replay excludes that dry-run signal and nonpublic `first_inputs`.
   - Strictly separates pure-LLM verification (`veridart_pure`) from deterministic CRUXEval-I inverse-execution ablation (`veridart_with_cruxi_inv`).
4. **Realistic Pricing (Self-Hosted GPU & Balanced Monotonic API):**
   - Evaluates **Modal self-hosted GPU** (batch GPU-seconds allocated by output tokens) alongside **Balanced Monotonic API pricing** (`pipeline/configs/models_balanced_api.yaml`, strictly scaling with parameter size: `1.7B` $0.05/$0.15, `4B` $0.15/$0.45, `8B` $0.50/$1.50 per 1M input/output tokens, calibrated to DashScope/OpenRouter tiers) plus a steep `1x/5x/20x` sensitivity tier. (The inverted Featherless 2026-11-11 catalog where 1.7B/4B cost more than 8B is retained only as a legacy anomaly reference.)
5. **Production-Style Online Service:**
   - OpenAI-compatible router service (`pipeline/service.py`) with multi-turn chat history forwarding, live online `cascade` / `dart` verification-escalation loops on `POST /v1/chat/completions`, OpenTelemetry GenAI logging, and `GET /metrics` telemetry.

---

## Headline Results

### Latest experiments

- **[Week 11 — token limits](weeks/week11_thinking_budget/README.md).** On 40 LiveCodeBench problems, increasing the cap from 16,384 to 24,576 tokens reduced truncation for all three models. Across 120 paired attempts per model, 1.7B, 4B and 8B passed 1, 3 and 5 more attempts respectively. All three required more active GPU time per pass. The two cutoffs share 360 generations, not 720 independent samples.
- **[Week 12 — offline routing](weeks/week12_lightweight_routing/README.md).** Replayed the Week 10 grid, not the Week 11 completions. Of the hybrid's 19 net additional passes over V2, 16 came from code reasoning. Without the MBPP public test list, the hybrid scored 79.17%. The 95% group-bootstrap interval for its absolute pilot score spans 75.04–85.26%. Rules were developed after inspecting this pilot.
- **[Week 13 — adaptive recovery](weeks/week13_adaptive_routing/README.md).** Local recovery passed 494/600; three extra passes over 491 came from one disputed task. Replaying specialist responses increased the total to 500 with 31 calls or 503 with 52.
- **[Week 14 — failure-aware routing](weeks/week14_failure_routing/README.md).** Ranking 30 specialist calls yielded 508/600 versus 500 without ranking. Removing the quota yielded 521 with 93 calls. On the separate three-mode transfer set, local argument search accounted for 552 of 665 net gains.
- **[Week 15 — pure routing](weeks/week15_pure_routing/README.md).** Adaptive passed 484/600 against 447 for fixed 8B Thinking, saving 34.21% in allocated batch GPU cost. On Pair100 it passed 84/100 versus 78, saving 16.21% in active decoding time. Both archives informed development. Adaptive is not the default local API policy.
  [Generalization experiments](weeks/week15_pure_routing/results/general/transfer3_summary.csv): the model-neutral profile lost 65 passes in direct transfer. With target-domain adaptation it gained 59 passes against an equally exposed baseline. Both comparisons use the same three-mode menu.

| Week 10 pilot replay | Passed / 600 | Pass rate | Simulated API USD / 1,000 |
|---|---:|---:|---:|
| Archived VeriDART (γ = 0.02) | 458 | 76.33% | 5.409 |
| V2, learned escalation | 462 | 77.00% | 4.956 |
| Revised routing, models only | 465 | 77.50% | 5.086 |
| Revised routing + literal solver | 481 | 80.17% | 4.820 |

[Source table](weeks/week12_lightweight_routing/results_hybrid/summary.csv) · [Paired differences](weeks/week12_lightweight_routing/results_hybrid/paired.csv). API estimates count all purchased drafts, not local tool CPU time. On a separate 2,095-problem non-thinking subset, **only** the solver was added to V2 (51.27% → 55.76%). This is not an independent test of the full hybrid.

### Historical results through Week 10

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
│   ├── week11*.py                             # Paired prefix experiment and timing audit
│   ├── week12*.py                             # Offline policies, solver, grading and replay
│   ├── week13*.py                             # Conditional recovery, checks and external experiments
│   ├── build_week11_12_docx.py                # Separate figures and Word reports by week
│   ├── configs/                               # Experiment & model pool YAML templates
│   └── tests/                                 # Unit tests and replay guardrails
├── weeks/                                     # Chronological research log (Results + Notes + Next-Week Plan)
│   ├── README.md                              # Week 3 through Week 15
│   ├── week03_literature_and_proposal/        # Literature review & problem framing
│   ├── week04_05_prototype_and_calibration/   # Initial prototype, calibration, mentor feedback
│   ├── week06_pilot_benchmark_540/            # First real 300-task pilot & truncation audit
│   ├── week07_main_pool_2433/                 # 2,433-task x 3-model x 5-run main collection
│   ├── week08_baselines_thinking_cascade/     # External baselines, 50x3x7 thinking grid, cascade
│   ├── week09_10_veridart_and_200x3x7/        # VeriDART-Code SOTA, 200x3x7 expansion, figures & CSVs
│   ├── week11_thinking_budget/                # Same-GPU measurements and paired intervals
│   ├── week12_lightweight_routing/            # V2, model-only and hybrid results
│   ├── week13_adaptive_routing/               # V3, transfer and SWE replay
│   ├── week14_failure_routing/                # Failure signals, execution and quotas
│   ├── week15_pure_routing/                   # Pure routing policies and local API
│   └── next_week_publication_plan.md          # Validation and release roadmap
├── docs/                                      # Proposal, methodology draft, bibliography, 114-router survey
├── data/                                      # Benchmark download scripts (raw files gitignored)
├── scripts/                                   # Kaggle CPU notebook builders & evaluation notebooks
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
| Data Science | DS-1000 | 800 | 40 | Historical dry-run; Week 12 checks syntax and bindings |
| Algorithm | LiveCodeBench | 133 | 40 | Public I/O examples |

All duplicate or sibling tasks (e.g., `humaneval_plus/N` & `humanevalfix/N`, `cruxeval_o/N` & `cruxeval_i/N`, DS-1000 perturbations) share a `metadata.group` key enforced by `StratifiedGroupKFold` and Leave-One-Dataset-Out splits to prevent data leakage.

---

## Reproducibility & Quickstart

```powershell
# 1. In a virtual environment, install dependencies and run tests
python -m pip install -r requirements.txt
python -m pytest pipeline/tests -q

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

See the [Week 3–12 index](weeks/README.md), [current service vs. experiments](docs/Pipeline_Router_Saat_Ini.md) and [validation plan](weeks/next_week_publication_plan.md). Published tables support result checks without a GPU. Full replay requires local raw archives excluded from Git.
