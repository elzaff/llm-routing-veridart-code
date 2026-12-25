# Validation and publication plan after Week 12

**Next decision:** test frozen policies on previously unseen source groups before making a general accuracy claim. [Week 11](../docs/Update_Week_11.md) reports same-GPU measurements. [Week 12](../docs/Update_Week_12.md) reports the exploratory pilot replay. No journal or submission phase has been selected.

---

## 1. Proposed Paper Framing

- **Working Title:** *VeriDART-Code: Breaking the Within-Task-Type Ceiling in Software Engineering LLM Routing via Execution-Verified Draft Agreement and Thinking Budgets*
- **Core Thesis:**
  1. Under repeated full-test execution labels (`36,495 + 4,200 = 40,695` runs) and realistic self-hosted/API cost accounting, **94.3% of the Oracle quality gap** lies *within* the same coding task type — causing prompt-only routers (`AvengersPro`, `RouterDC`, `RouteLLM`, `IRT-Router`, `FLARE`, `EquiRouter`, `CP-Router`) to saturate near task-type priors.
  2. Keep the historical VeriDART evaluation separate from V2. The [setup audit](week12_lightweight_routing/Rencana_Week_12_VeriDART_V2.md) limits the interpretation of earlier DS-1000 dry runs.
  3. Report model selection and deterministic tool assistance separately. The hybrid reached 80.17% on a reused pilot, but the model-only revision reached 77.50%. The hybrid dropped to 79.17% without MBPP test lists.
  4. **Pricing & Hardware Insight:** Realistic hardware throughput (`4B-think` on A10 costing 85.5% of `8B-think` on L40S) and inverted API catalogs (Featherless 2026-11-11) fundamentally change routing Pareto frontiers — underscoring why routing papers must report both GPU-seconds and proportional API sensitivity.

---

## 2. Completed work and remaining experiments

[Week 11](week11_thinking_budget/README.md) tested both token limits on one RTX 5090. At 24,576 tokens, truncation remained above 5% for all three models. These measurements do not estimate cloud savings. [Week 12](week12_lightweight_routing/README.md) tested routing and tool assistance without new model generations.

| Priority | Experiment | Compute & Cost | Why Reviewers Will Ask |
|---|---|---|---|
| **P0** | Freeze V2, revised model-only and hybrid policies before evaluating new problem groups | Budget and hardware to be agreed before generating outputs | Distinguish generalization from pilot-specific rule selection |
| **P0** | Repeat with and without public test lists; report solver abstentions and task-level outcomes | Reuse the same new grid for both conditions | Measure reliance on public tests and the reasoning task mix |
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
