# Next-Week & Paper Publication Plan (Week 11+)

**Goal:** Convert the verified Week 3–10 empirical findings and **VeriDART-Code** into a camera-ready research paper (target venues: **EMNLP / ACL / ICSE / FSE / arXiv preprint**) with mentor Mas Kurnia, backed by a fully reproducible public GitHub artifact.

---

## 1. Proposed Paper Framing

- **Working Title:** *VeriDART-Code: Breaking the Within-Task-Type Ceiling in Software Engineering LLM Routing via Execution-Verified Draft Agreement and Thinking Budgets*
- **Core Thesis:**
  1. Under repeated full-test execution labels (`36,495 + 4,200 = 40,695` runs) and realistic self-hosted/API cost accounting, **94.3% of the Oracle quality gap** lies *within* the same coding task type — causing prompt-only routers (`AvengersPro`, `RouterDC`, `RouteLLM`, `IRT-Router`, `FLARE`, `EquiRouter`, `CP-Router`) to saturate near task-type priors.
  2. **VeriDART-Code** combines lightweight post-draft verification signals (public sample tests, leak-free DS-1000 dry-run execution, cyclic 2-draft DART agreement, and conformal false-accept calibration) inside a unified action space (`direct`, `cas1`, `dart2`, `No-Think -> Think`, `cas3`).
  3. VeriDART-Code is the **only** method that statistically beats the strongest fixed model (`+2.07 pp`, 95% CI `[+1.22, +2.98]`, closing **19.2%** pure / **35.3%** ablation of the Oracle gap) while cutting GPU cost **22.2%–49.6%** on 2,433 tasks, and cutting proportional API cost **21.7%–52.8%** while exceeding `Qwen3-8B-Think` (`74.50%`) on the 200×3×7 thinking grid.
  4. **Pricing & Hardware Insight:** Realistic hardware throughput (`4B-think` on A10 costing 85.5% of `8B-think` on L40S) and inverted API catalogs (Featherless 2026-11-11) fundamentally change routing Pareto frontiers — underscoring why routing papers must report both GPU-seconds and proportional API sensitivity.

---

## 2. Targeted Week 11–12 Experiments (High ROI for Peer Review)

| Priority | Experiment | Compute & Cost | Why Reviewers Will Ask |
|---|---|---|---|
| **P0** | **Algorithm thinking cap 24,576 tokens** (or guided thinking truncation) on the 40 LiveCodeBench tasks in `200×3×7` | Modal L40S/A10 (~$2–$4 free credit; ask approval before running) | Drops algorithm thinking truncation from 28–38% to <5%, closing the remaining gap on `algorithm`. |
| **P0** | **Same-GPU throughput parity probe** (run `4B-orig-think` & `1.7B-think` on L40S FP8 / matched hardware vs `8B-think`) | Modal L40S (~$2–$3 free credit; ask approval) | Directly validates whether matched-GPU pricing unlocks 35–50% self-hosted GPU savings on `200×3×7`. |
| **P1** | **Component ablation table on Kaggle CPU ($0)** for VeriDART-Code (`No-AST`, `No-DART`, `No-DryRun`, `No-Conformal`, `No-Think2Think`) | Kaggle CPU (**$0**) | Essential paper Table 4 showing marginal contribution of every VeriDART module. |
| **P1** | **Online end-to-end latency benchmark** of `pipeline/service.py` (`direct` vs `cascade` vs `dart`) with P50/P95/P99 latency breakdown | Local / Modal CPU (~$0.10) | Demonstrates production deployment viability & verifies `/metrics` telemetry. |
| **P2** | **Optional sample expansion `200 -> 400` tasks** on 7-option thinking grid (if target venue requests <±1.5 pp GPU CI) | Modal GPU (~$16–$18 free credit; ask approval) | Tightens 95% bootstrap CI on 7-option GPU gate. |

---

## 3. Manuscript Structure & Artifact Mapping

| Paper Section | Verified Source Files in This Repo |
|---|---|
| Sec. 1 Introduction & Motivation | `docs/Proposal_KP_LLM_Routing.md`, `weeks/week08_baselines_thinking_cascade/README.md` |
| Sec. 2 Related Work (114-Router Taxonomy) | `docs/SOTA_Survey_114_Routers.txt`, `docs/Daftar_Pustaka.md` |
| Sec. 3 Execution Benchmark & Cost Accounting | `pipeline/adapters.py`, `pipeline/cost.py`, `weeks/week07_main_pool_2433/README.md` |
| Sec. 4 VeriDART-Code Methodology | `pipeline/week9_pre_routers.py`, `pipeline/week9_veridart.py`, `docs/Naskah_Metodologi_Usulan.md` |
| Sec. 5 Main Results (2,433 & 200×3×7) | `weeks/week09_10_veridart_and_200x3x7/results/*.csv`, `figures/fig1..fig4.png` |
| Sec. 6 Ablations, LODO, Temporal & Hardware Insights | `weeks/week09_10_veridart_and_200x3x7/README.md`, `weeks/week09_10_veridart_and_200x3x7/Laporan_Week_9_10.md` |
| Sec. 7 Online Service & Ethics/Limitations | `pipeline/service.py`, `weeks/week09_10_veridart_and_200x3x7/Laporan_Week_9_10.md` |

---

## 4. Artifact & Release Checklist (Before Camera-Ready / Public Release)

- [x] Segment weekly results, reports, figures, and notes under `weeks/`
- [x] Separate legacy prototype into `archive/legacy_prototype/`
- [x] Add `.gitignore` blocking secrets, personal presentation scripts, raw 40k `.txt` dumps, and >90 MB PDFs
- [x] Add `CITATION.cff` and publication-grade root `README.md`
- [x] Pass 69/69 unit tests (`pipeline/tests/`)
- [x] Push clean segmented repository to GitHub (`elzaff/llm-routing-veridart-code`)
- [ ] Upload anonymized full raw generation archive (`runs/kurnia_modal/main` + `runs/week9/pilot_200x3x7`) to Zenodo / Hugging Face Datasets with DOI link in `README.md`
- [ ] Draft LaTeX paper (ACL/IEEE template) with Mas Kurnia
