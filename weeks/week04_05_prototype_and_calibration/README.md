# Week 4–5: Initial Prototype, Calibration, and Mentor Architecture Audit

## Objective
Validate Modal inference serving and calibration concepts, gather structured mentor feedback from Mas Kurnia, and transition from an exploratory prototype into a reproducible research harness (`pipeline/`).

## Key Outcomes & Notes
- **Clean separation of prototype vs research harness:** Archived early demo scripts (`calibration.py`, `data_loader.py`, `modal_inference.py`, `routing.py`, `server.py`, `web/`) under [`../../archive/legacy_prototype/`](../../archive/legacy_prototype/) so zero thesis/paper claims rely on demo code.
- **Built core `pipeline/` architecture:**
  - Unified prompt template (`pipeline/prompts.py`) preventing dataset-format leakage.
  - Benchmark adapters & reference-solution verification (`pipeline/adapters.py`, `pipeline/datasets.py`) with `metadata.group` deduplication across HumanEval+/HumanEvalFix, CRUXEval-O/I, and DS-1000 perturbations.
  - Isolated execution harness (`pipeline/execution.py`), GPU-second + API cost module (`pipeline/cost.py`), kNN-shrinkage router + RCI (`pipeline/router.py`), and nested grouped CV (`pipeline/evaluate.py`).
- **Critical mentor feedback (Mas Kurnia):** Documented in [`../../docs/Hasil_Feedback_Mentor.md`](../../docs/Hasil_Feedback_Mentor.md) — flagged sampling temperature (`0.2` too low for Qwen3 model cards), truncation bias on algorithm problems, batching effects on GPU-seconds, and the necessity of separating GPU self-hosted costs from public API costs.

## Artifacts
- `Update_LLM_Routing_Week4_Week5.docx`
- `Update_Topik1_Week4_Week5_Revisi.docx`
- Mentor feedback log: [`../../docs/Hasil_Feedback_Mentor.md`](../../docs/Hasil_Feedback_Mentor.md)

## Plan for Next Week (Week 6)
1. Run the first real multi-model, multi-benchmark pilot (`runs/pilot/`, 300 stratified tasks × 4 models × 3 runs = 3,600 outputs) on Modal A10G.
2. Quantify stochastic run-to-run variance (justifying 3–5 repeats) and run a 774-task × 5-model truncation audit (`runs/full2/`).
3. Test nested-CV threshold (`tau`) selection and offline execution verifier replay.
