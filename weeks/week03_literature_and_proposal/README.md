# Week 3: Literature Review & Problem Framing

## Objective
Survey LLM routing for software engineering, verify novelty boundaries against existing coding routers (`Routesplain`, `CoDyn`, `SWE-Router`, `ACRouter`), and formulate testable research questions (RQ1–RQ4).

## Key Outcomes & Decisions
- **Honest scientific positioning:** Avoided claiming "first coding router"; instead positioned the research around **execution-verified repeated evaluation** (3–5 stochastic runs instead of noisy single-run or LLM-as-a-judge labels), **realistic self-hosted GPU vs API cost modeling**, **testing Lee (2026)'s task-type hypothesis**, and **Routing Collapse Index (RCI)** diagnostics.
- **Research Questions locked:**
  - RQ1: Quality-cost efficiency under repeated full-test execution labels.
  - RQ2: Impact of realistic token/reasoning/GPU-second pricing vs naive per-token proxies.
  - RQ3: Whether task-type selection explains most routing gains in software engineering.
  - RQ4: Out-of-distribution generalization via Leave-One-Dataset-Out (LODO) and unified prompt templates.
- **Benchmark selection:** Selected HumanEval+, MBPP+, HumanEvalFix, CRUXEval-O/I, DS-1000, and LiveCodeBench; rejected DebugBench (requires LeetCode online judge, unsuitable for local execution labels).

## Notes
- Initial Week 3 slide deck (`KP LLM Routing Week 3.pdf`, 91.1 MB) is kept locally and excluded from GitHub via `.gitignore` to stay well below GitHub's 100 MB per-file limit (duplicate copy `Fazle_KP LLM Routing Week 3.pdf` removed during repo cleanup).
- Core proposal and bibliography documents are maintained in [`../../docs/Proposal_KP_LLM_Routing.md`](../../docs/Proposal_KP_LLM_Routing.md), [`../../docs/Naskah_Metodologi_Usulan.md`](../../docs/Naskah_Metodologi_Usulan.md), and [`../../docs/Daftar_Pustaka.md`](../../docs/Daftar_Pustaka.md).

## Plan for Next Week (Week 4–5)
1. Build an initial Qwen routing & calibration demo on Modal to validate end-to-end serving latency and cost measurement.
2. Design the clean, leak-free experimental harness (`pipeline/`) separate from demo code, enforcing unified prompt formatting and grouped CV.
3. Review architecture and experimental design with mentor Mas Kurnia.
