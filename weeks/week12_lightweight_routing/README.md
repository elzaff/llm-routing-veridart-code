# Week 12 · Model routing versus tool assistance

The revised **model-only** policy passed 465/600 decisions (77.50%). The **hybrid** passed 481/600 (80.17%) by solving some literal requests locally before asking an LLM. The hybrid is an exploratory follow-up, not the learned V2 policy and not a deployment. [Combined Week 11–12 report](../../docs/Update_Week_11_12.md) · [Word](Update_LLM_Routing_Week11_Week12.docx)

![Pilot differences versus V2. The model-only interval crosses zero; the hybrid interval is positive.](figures/routing.png)

| Comparison on the same 200 problems | Change, percentage points | Paired 95% interval |
|---|---:|---:|
| Revised model-only minus V2 | +0.50 | −0.34 to +1.68 |
| Hybrid minus V2 | +3.17 | +1.00 to +5.78 |

The 5,000 bootstrap draws resample 199 source groups with all three repeats together (seed 42). The intervals do not account for choosing rules after looking at the pilot. The hybrid's absolute 95% interval spans 75.04–85.26%. Without MBPP test lists it passed 475/600 (79.17%). Simulated API cost was $4.820/1,000 for the main hybrid, excluding local CPU time. Up to two LLM calls are billed per request.

## Evidence and sequence

1. [Initial contract rule V0](Riset_Week_12.md) and [pre-training audit](Rencana_Week_12_VeriDART_V2.md). Historical Week 10 scores remain archive comparisons, not corrected reruns.
2. [V2 results](Laporan_Week_12.md): 462/600, matching V0 with 26 additional calls. [Fold choices](results_v2/selection.csv) · [Pilot decisions](results_v2/pilot_decisions.csv) · [Input hashes](results_v2/manifest.json).
3. [Hybrid study](Riset_Week_12_Hybrid.md): 16 of 19 net gains over V2 came from code reasoning. [Scores](results_hybrid/summary.csv) · [Intervals](results_hybrid/paired.csv) · [Task types](results_hybrid/slices.csv) · [Pairing sensitivity](results_hybrid/pairings.csv) · [Decisions](results_hybrid/pilot_decisions.csv).
4. The separate non-thinking pool excludes pilot groups (2,095 tasks, 10,475 decisions). Adding **only** the solver to V2 changed 51.27% to 55.76%. No non-reasoning decisions changed. [Transfer trace](results_hybrid/transfer_decisions.csv).

## Reproduction

To rebuild the figures and Word report, run from the repository root with Pandoc and the `scientific-visualization` skill installed. Set `SCIENTIFIC_VISUALIZATION` to its directory. The builder uses the committed CSV files, not raw prompts or GPUs. Pass `--force` only to replace the generated figures and report.

```sh
uv run --no-project --with matplotlib==3.11.2 --with python-docx --with numpy python -m pipeline.build_week11_12_docx --force
```

Full replay additionally requires the frozen `tasks.jsonl`, `runs.jsonl` and `raw/` trees under `runs/week9/pilot_200x3x7/` and `runs/kurnia_modal/main/`. These raw archives are **not** in Git. Use a separate checkout to avoid replacing published timing traces. Week 11 outputs are not inputs to this replay.

```sh
python -m pytest -q pipeline/tests/test_week12.py pipeline/tests/test_week12_hybrid.py
python -m pipeline.week12_replay
python -m pipeline.week12
uv run --no-project --with numpy --with scikit-learn --with pydantic-monty==1.7.0 python -m pipeline.week12_hybrid
```

[Routing rules](../../pipeline/week12_contract.py) · [Literal solver](../../pipeline/week12_literal.py) · [Independent grading](../../pipeline/week12_hybrid.py) · [Validation plan](../next_week_publication_plan.md)
