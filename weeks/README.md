# Weekly Research Log (Week 3 – Week 10 + Publication Plan)

Every research milestone is segmented chronologically below. Each week folder contains its **verified results**, **engineering & mentor notes**, **reports/slides**, and the **plan for the following week**.

| Week | Folder | Focus | Key Quantitative Outcome | Next-Week Pivot |
|---|---|---|---|---|
| **Week 3** | [`week03_literature_and_proposal/`](week03_literature_and_proposal/README.md) | Literature review & problem framing | Positioned empirical study on repeated execution labels, realistic costs, and Lee (2026) hypothesis | Build initial prototype & calibration harness |
| **Week 4–5** | [`week04_05_prototype_and_calibration/`](week04_05_prototype_and_calibration/README.md) | Modal demo prototype, calibration, mentor audit | Separated demo (`archive/legacy_prototype/`) from scientific harness (`pipeline/`); incorporated mentor feedback on truncation, thinking mode, and GPU vs API cost | Run controlled multi-benchmark pilot (`runs/pilot`) |
| **Week 6** | [`week06_pilot_benchmark_540/`](week06_pilot_benchmark_540/README.md) | 300-task pilot (3,600 runs) + 774-task truncation audit | 4B beat 8B on function writing (76.0% vs 69.8%); uncovered 6.6% run variance and 31–50% algorithm truncation at 1k–3k tokens | Scale to balanced 2,433 tasks × 5 runs at 8,192 tokens |
| **Week 7** | [`week07_main_pool_2433/`](week07_main_pool_2433/README.md) | Main pool 2,433 tasks × 3 models × 5 runs (36,495 outputs) | Truncation <3% on all non-thinking models; `router_tuned` 49.93% vs 8B 50.05% (-18% GPU); Qwen3-4B-2507 +7.28 pp over 4B-original | Add external SOTA baselines, 7-option thinking grid, coding features, cascade |
| **Week 8** | [`week08_baselines_thinking_cascade/`](week08_baselines_thinking_cascade/README.md) | External routers, 50×3×7 thinking pilot, coding features, cascade | Task-Type-Best 50.67% (-18.9% GPU); Cascade 50.80% (-34.0% GPU, sample-test CPU $0.001/1k); **94.3% Oracle gap is within-task-type**; Ridge coding router saved 25.1% GPU at 80.0% on 50×3×7 | Build VeriDART-Code to break within-type ceiling & expand 7-option grid 50 -> 200 |
| **Week 9–10** | [`week09_10_veridart_and_200x3x7/`](week09_10_veridart_and_200x3x7/README.md) | 114-router survey, VeriDART-Code SOTA, 200×3×7 thinking grid, API sensitivity, live service | **2,433 GPU:** VeriDART pure **52.12%** (+2.07 pp, **+22.2% saving, Gate Pass**) & **51.53%** (**+43.4% saving, Gate Pass**); ablasi CRUX-I **53.87%** (35.3% Oracle gap). **200×3×7:** VeriDART beats 8B-think (74.50%) across all 4 pricing regimes (up to **76.33%** at +21.7% Gate Pass & **75.17%** at **+52.8%** proportional API) | Execute [`next_week_publication_plan.md`](next_week_publication_plan.md) for paper submission |

---

## Navigation

- Core proposal, methodology draft, bibliography, and 114-router survey: [`../docs/`](../docs/)
- Next-week / paper publication roadmap (Week 11+): [`next_week_publication_plan.md`](next_week_publication_plan.md)
