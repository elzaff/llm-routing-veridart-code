# Week 11 · Does a longer thinking budget help?

On the same RTX 5090, raising the output cap from 16,384 to 24,576 tokens cut truncation for every model. It also increased active GPU seconds per pass for every model. The higher cap gave the largest observed accuracy gain to 8B. This is a decoding experiment, **not a router comparison**.

| Qwen3 thinking | Passes at 16,384 → 24,576 | Truncated at 16,384 → 24,576 | Accuracy change, pp [95% CI] | Active GPU seconds/pass |
|---|---:|---:|---:|---:|
| 1.7B | 48 → 49 | 44 → 10 | +0.83 [0.00, 2.50] | 268.69 → 307.87 |
| 4B Original | 74 → 77 | 39 → 17 | +2.50 [0.00, 6.67] | 247.73 → 284.98 |
| 8B | 71 → 76 | 43 → 15 | +4.17 [0.83, 8.33] | 330.96 → 373.33 |

![Paired accuracy differences in percentage points. Only the 8B interval lies entirely above zero.](figures/budget.png)

40 LiveCodeBench problems × 3 repeats × 3 models = 360 generations. Each lower-cap observation reuses a prefix or the same completed answer. Each cell has 120 attempts, not 120 independent problems. Percentile intervals resample whole problems 5,000 times (seed 42), without multiplicity correction. Active time excludes deliberate pauses; wall time includes them. Neither measures a cloud bill.

## Inspect or reproduce

[Week 11 summary in Indonesian](../../docs/Update_Week_11.md) · [Word report](Update_LLM_Routing_Week11.docx) · [Figure provenance](figures/provenance.json)

To rebuild only this report and its chart from the committed CSV, install Pandoc, set `SCIENTIFIC_VISUALIZATION` to the `scientific-visualization` skill directory, and run from the repository root:

```sh
uv run --no-project --with matplotlib==3.11.2 --with python-docx --with numpy python -m pipeline.build_week11_12_docx --week 11 --force
```

- [Indonesian report and all intervals](Laporan_Week_11.md) · [720 paired observations](per_run.csv) · [Six configurations](summary.csv) · [Figure and document builder](../../pipeline/build_week11_12_docx.py).
- [Generation driver](../../pipeline/week11.py) targets Windows, RTX 5090, CUDA PyTorch, Transformers 4.57.6, `psutil`, `nvidia-ml-py`, `requests` and Docker with `python:3.12-slim`. The frozen 40-problem input `runs/week11/tasks.jsonl` is local, not distributed. The driver checks its digest. Do not start the GPU experiment just to reproduce the figures.
- [Weights](../../pipeline/week11_weights.py) · [Decoding](../../pipeline/week11_decode.py) · [Grading](../../pipeline/week11_grade.py) · [Statistics](../../pipeline/week11_report.py).

[Research log](../README.md) · [Week 12: a separate replay](../week12_lightweight_routing/README.md)
