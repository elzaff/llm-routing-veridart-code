# Kurnia Modal run: data selection

- Raw tasks: 3355
- After exact deduplication: 3350 (5 duplicates removed)
- All-full-tests-visible tasks excluded from clean primary pool: 4
- Eligible tasks: 3346
- Planned cap: at most 800 tasks per task type; expected main matrix n=2433.
- Smoke run: 50 tasks × 3 models × 1 run completed on A10; 4/150 outputs were capped at 6,144 tokens.
- Main generation cap: 8,192 tokens; estimated Modal GPU + model-container CPU/memory about $17 from smoke output lengths. The 36,495 Modal test executions add about $1 if they match the smoke test's measured $0.0043 per 150 candidates; a timeout-based ceiling is about $16, so a conservative total is about $33 before follow-up controls.
- Estimated equivalent API token cost for the main matrix: about $1.00 using the DeepInfra proxy prices dated 2026-11-10; actual GPU cost is reported separately.
- GPU decision: keep the main run on Modal A10. A paired probe on 50 balanced prompts (one repeat) measured Qwen3-4B L40S at 1.184× speed and 1.351× total-compute cost vs A10; Qwen3-8B at 1.354× speed and 1.181× cost. L40S therefore misses the equal-or-lower-cost condition, so the unfinished 4B/8B batches resume on A10. The A30 MCI host remains excluded because its 4 GiB system-RAM cap is below this vLLM worker's 16 GiB request. L40S needs about 1.60× throughput to lower total GPU+CPU+memory cost at this worker's resource request.
- Pause/resume: Qwen3-1.7B completed 12,165 responses on A10 and is reused. The in-flight 4B/8B calls were canceled without partial-result checkpoints and restarted on A10; their canceled call IDs are preserved in `main/calls.paused_2026-11-10.json`.

## Eligible task counts by type

- algorithm: 133 eligible; 133 sampled
- bug_fixing: 160 eligible; 160 sampled
- code_reasoning: 1587 eligible; 800 sampled
- data_science: 926 eligible; 800 sampled
- function_writing: 540 eligible; 540 sampled

## Excluded leakage candidates

- humanevalfix/34
- humanevalfix/104
- humanevalfix/163
- livecodebench/abc391_a

## Exact duplicate pairs removed

- ds1000/135 / ds1000/177
- ds1000/137 / ds1000/179
- ds1000/138 / ds1000/180
- ds1000/515 / ds1000/516
- ds1000/621 / ds1000/622

Main matrix: qwen3-1.7b, qwen3-4b (Instruct-2507), qwen3-8b; five runs each.
Version control: qwen3-4b and qwen3-4b-original on the same 50-per-type balanced sample (same seed), five runs each.
Thinking check: qwen3-1.7b-think, 16,384 max output tokens, on the matched 50-per-type subset; A10 startup is included in the Modal timings.

## Commands

```powershell
$env:MODAL_PROFILE = "riset-kp"
modal deploy pipeline/modal_batch.py
python -m pipeline.cli pilot --tasks runs/kurnia_modal/eligible_tasks.jsonl --models qwen3-1.7b,qwen3-4b,qwen3-8b --per-type 800 --repeats 5 --config pipeline/configs/kurnia_modal.yaml --output runs/kurnia_modal/main --sandbox
python -m pipeline.cli pilot --tasks runs/kurnia_modal/eligible_tasks.jsonl --models qwen3-4b,qwen3-4b-original --per-type 50 --repeats 5 --config pipeline/configs/kurnia_modal.yaml --output runs/kurnia_modal/version_control --sandbox
python -m pipeline.cli pilot --tasks runs/kurnia_modal/eligible_tasks.jsonl --models qwen3-1.7b-think --per-type 50 --repeats 5 --config pipeline/configs/kurnia_modal.yaml --output runs/kurnia_modal/thinking_control --sandbox
python -m pipeline.latency_probe runs/kurnia_modal/main
python -m pipeline.extra_experiments runs/kurnia_modal/main --strongest qwen3-8b --mentor2
python -m pipeline.llmrouterbench_baseline runs/kurnia_modal/main
modal deploy pipeline/modal_batch.py
python -m pipeline.gpu_probe runs/kurnia_modal/smoke
```
