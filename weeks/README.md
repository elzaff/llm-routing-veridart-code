# Weekly Research Log (Week 3–15)

Indonesian reports:
- Week 11: Thinking budgets · [Markdown](../docs/Update_Week_11.md) · [Word](week11_thinking_budget/Update_LLM_Routing_Week11.docx)
- Week 12: Routing and tool assistance · [Markdown](../docs/Update_Week_12.md) · [Word](week12_lightweight_routing/Update_LLM_Routing_Week12.docx)
- Week 13: Adaptive recovery · [Markdown](../docs/Update_Week_13.md) · [Word](week13_adaptive_routing/Update_LLM_Routing_Week13.docx)
- Week 14: Failure-aware routing · [Markdown](../docs/Update_Week_14.md) · [Word](week14_failure_routing/Update_LLM_Routing_Week14.docx)
- Week 15: Pure routing · [Markdown](../docs/Update_Week_15.md) · [Word](week15_pure_routing/Update_LLM_Routing_Week15.docx)

To rebuild one report, set `SCIENTIFIC_VISUALIZATION` to the skill directory containing `assets/` and `scripts/`. With Pandoc, Matplotlib, NumPy and python-docx installed, run `python -m pipeline.build_week13_15_docx --week 15 --force` from the repository root. Substitute `13` or `14` for the other weeks. Omit `--force` to protect existing exports.

| Week | Folder | Focus | Key Quantitative Outcome | Next-Week Pivot |
|---|---|---|---|---|
| **Week 3** | [`week03_literature_and_proposal/`](week03_literature_and_proposal/README.md) | Literature review & problem framing | Positioned empirical study on repeated execution labels, realistic costs, and Lee (2026) hypothesis | Build initial prototype & calibration harness |
| **Week 4–5** | [`week04_05_prototype_and_calibration/`](week04_05_prototype_and_calibration/README.md) | Modal demo prototype, calibration, mentor audit | Separated demo (`archive/legacy_prototype/`) from scientific harness (`pipeline/`); incorporated mentor feedback on truncation, thinking mode, and GPU vs API cost | Run controlled multi-benchmark pilot (`runs/pilot`) |
| **Week 6** | [`week06_pilot_benchmark_540/`](week06_pilot_benchmark_540/README.md) | 300-task pilot (3,600 runs) + 774-task truncation audit | 4B beat 8B on function writing (76.0% vs 69.8%); uncovered 6.6% run variance and 31–50% algorithm truncation at 1k–3k tokens | Scale to balanced 2,433 tasks × 5 runs at 8,192 tokens |
| **Week 7** | [`week07_main_pool_2433/`](week07_main_pool_2433/README.md) | Main pool 2,433 tasks × 3 models × 5 runs (36,495 outputs) | Truncation <3% on all non-thinking models; `router_tuned` 49.93% vs 8B 50.05% (-18% GPU); Qwen3-4B-2507 +7.28 pp over 4B-original | Add external SOTA baselines, 7-option thinking grid, coding features, cascade |
| **Week 8** | [`week08_baselines_thinking_cascade/`](week08_baselines_thinking_cascade/README.md) | External routers, 50×3×7 thinking pilot, coding features, cascade | Task-Type-Best 50.67% (-18.9% GPU); Cascade 50.80% (-34.0% GPU, sample-test CPU $0.001/1k); **94.3% Oracle gap is within-task-type**; Ridge coding router saved 25.1% GPU at 80.0% on 50×3×7 | Build VeriDART-Code to break within-type ceiling & expand 7-option grid 50 -> 200 |
| **Week 9–10** | [VeriDART-Code](week09_10_veridart_and_200x3x7/README.md) | 114-router survey, 200×3×7 grid, API sensitivity and live service | Historical results: 52.12% on 2,433 tasks (GPU pricing); 76.33% on the balanced API pilot | Isolate token limits on one GPU |
| **Week 11** | [Thinking budgets](week11_thinking_budget/README.md) | 40 LiveCodeBench tasks, 3 models, 3 repeats on one RTX 5090 | Extending the same generations to 24,576 tokens added 1, 3 and 5 passes for 1.7B, 4B and 8B; active time per pass increased | Test routing without generating another grid |
| **Week 12** | [Lightweight routing](week12_lightweight_routing/README.md) | Two-call replay, model selection and a separate literal solver | 77.00% V2, 77.50% revised model-only, 80.17% tool-assisted on the reused pilot; 79.17% without MBPP test lists | Freeze rules and evaluate unseen problem groups |
| **Week 13** | [Adaptive recovery](week13_adaptive_routing/README.md) | Local recovery and specialist selection | [Local](week13_adaptive_routing/results_local/pilot_summary.csv): 494/600. [Specialist](week13_adaptive_routing/results_selective/pilot_summary.csv): 500/600 selective, 503/600 unrestricted | Audit disputed task and specialist cost |
| **Week 14** | [Failure-aware routing](week14_failure_routing/README.md) | Public execution and specialist allocation | [Pilot](week14_failure_routing/results/pilot_summary.csv): 508/600 capped, 521/600 uncapped. [Transfer](week14_failure_routing/results/transfer_summary.csv): 6,647/10,475 | Validate at matched cost on unseen groups |
| **Week 15** | [Pure routing and local API](week15_pure_routing/README.md) | At most two unmodified model answers | [Adaptive replay](week15_pure_routing/results/adaptive/summary.json): 484/600 pilot, 47/50 grid, 84/100 Pair100 | Freeze rules before testing on unseen groups |

---

## Navigation

- Core proposal, methodology draft, bibliography, and 114-router survey: [`../docs/`](../docs/)
- Validation and release roadmap: [next steps](next_week_publication_plan.md)
