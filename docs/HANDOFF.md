# Handoff

> Generated: 2026-11-24  
> Project: LLM Routing  
> Session summary: Recapped Mas Kurnia’s Week 7 feedback, tested local Ollama models on MCI, and estimated Modal runtime, cost, and safety; no Modal job launched in this session.

## Goal

Evaluate whether per-task routing improves coding-task quality/cost over fixed models and established LLM routers. Follow Mas Kurnia’s sequence: establish baselines from existing outputs first; run the Qwen3 thinking grid next; evaluate per-task routing; measure latency/sample-test costs and cascade last.

## Current State

**Working:**

- Plan saved in `Rencana_Week_8_Router_Coding_dan_Anggaran.md`.
- Local model inventory confirmed on SSH host `pc-d`: NVIDIA A30 (24 GB VRAM), Ollama 0.33.1, 32 GB host RAM.
- Isolated local smoke report saved at `/home/mci/fazle/llm-routing-smoke/smoke-2026-11-22.md`; unrelated `pcd-rfnet-pilot` files were not touched.
- Qwen3.5 4B Q8 thinking-off and `bpmn-qwen-coder` 30B Q4 generated code. No generated code was executed; no pass-rate conclusion.
- Ollama model was unloaded after testing. Latest observed `ollama ps` was empty.

**Blocked / not done:**

- Ollama system service remains active. It was idle at check time (no active models/API connections), but `sudo -n systemctl stop ollama` failed with exact error: `sudo: a password is required`. Last verified service state: `active`; process PID 2465 `/usr/local/bin/ollama serve`. User can stop it on MCI with `sudo systemctl stop ollama`. It does not run this assistant.
- No new Modal job was started in this session.
- Modal execution safety is not full sandboxing; see below.

## Mas Kurnia’s Week 7 Feedback

1. Run baselines first, including LLMRouterBench, using existing outputs. Decide early whether router adds value.
2. No separate thinking-control experiment. Add Qwen3 hybrid 4B (not 2507) to one grid: 1.7B / hybrid 4B / 8B × thinking on/off, plus 4B-2507 as an extra option.
3. Run latency and sample-test cost last; sample-test cost belongs to cascade evaluation.
4. Add pass rate, cost, and mean input/output tokens per model × task type; standalone Qwen3-4B, oracle, best model per type; LODO; truncation per model × task type.
5. Router currently seems to learn task type only. Function writing/algorithms mostly map to 4B; code reasoning/data science to 8B. Split oracle gap into between-type gap (best per type vs strongest overall) and within-type gap (oracle vs best per type).
6. Compare against other coding LLM routers. Cascade stays last.

The planned 7 options are: Qwen3 1.7B off/on, Qwen3 hybrid 4B off/on, Qwen3 8B off/on, and Qwen3-4B-2507. `25 × 1 × 7` means 25 tasks, one generation per task/option: 175 outputs. `250 × 3 × 7` means 250 tasks, three seeded repeats per task/option: 5,250 outputs.

Week 7 summary in the saved plan: 2,433 tasks × 3 options × 5 runs. Existing-output results: GPU best-per-type 50.67% at $0.159/1k tasks; tuned router 49.93% at $0.161/1k; API fixed 8B 50.05% at $0.078/1k. Oracle gap 10.80 pp: 0.92 pp between task types, 9.88 pp within task type. Recompute/verify before citing as final.

## Local MCI Model Test

- Workspace: `/home/mci/fazle/llm-routing-smoke`; `/home/mci/fazle` already contains an unrelated RFNet/BRATS project. No `/home/mci/fasel` directory was found.
- Installed/local candidates: `qwen3.5:4b-q8_0` (4.7B, 5.3 GB), `qwen3.5:9b-q8_0` (9.7B, 10 GB), `qwen3.5:35b-a3b-q4_K_M` (36B, 23 GB), `bpmn-qwen-coder:30b-q4_k_m` (30.5B, 18 GB). Raw GGUF files also exist for Qwen3-Coder-30B-A3B and Qwen3.8-27B. Qwen3.5 is a challenger, not the planned Qwen3 baseline.
- Same synthetic `merge_intervals` prompt used for comparisons.
- Qwen3.5 4B thinking off: 168 output tokens; 11.54 s cold load, 2.07 s generation, 13.77 s total; complete code.
- Qwen3.5 4B thinking on: caps of 512 and 2,048 tokens were exhausted before final code. Do not conclude thinking is useless generally; this task/cap combination failed to return code.
- `bpmn-qwen-coder` 30B Q4: 141 output tokens; 48.59 s cold load, 1.21 s generation, 50.23 s total; completed but violated “no Markdown” instruction.
- Neither model output was executed, so no correctness/pass-rate score. Full detail in the smoke report.

## Modal Estimates and Guardrails

Saved budget estimate (price snapshot dated 2026-11-10; verify current Modal billing/credits before running):

| Work | Estimated A10 worker time | Estimated cloud cost |
| --- | ---: | ---: |
| Reuse old outputs / baseline | 0 GPU hours | $0 GPU |
| 25 × 1 × 7 smoke | 0.6–1.1 aggregate hours | $0.87–1.62 |
| 250 × 3 × 7 pilot | 9.8–25.7 aggregate hours | $14–37 |
| 150 × 3 × 7 fallback | about 60% of 250-task pilot | $8.56–22.15 |
| Full 2,433 × 5 × 7, no reuse | 155–412 hours; 6.5–17 days serial | $221–588 |

A prior smoke (50 tasks × 1 × 8 options) actually billed $2.93; earlier estimates undercounted model load and 8B thinking. Treat all projections as ranges, not caps.

- Parallelism can reduce wall time, not total GPU work/bill. The measured 8B-thinking rate was about 40.93 s/output; 750 outputs for its arm alone is roughly 8.5 A10-hours. A 250×3×7 pilot cannot meet <4 h with one worker per option.
- Lower-cost proposal: baseline locally, screen 50×1×7, then repeat only finalists. A 50×3×7 mini-pilot may fit under 4 h with one parallel worker per option, but this is unverified and depends on 4B-thinking runtime and account concurrency.
- `pipeline/modal_batch.py`: A10, 4 CPU, 16 GiB RAM, 12-hour function timeout; model cache in named Modal Volumes. Batch returns only after generation; shard/checkpoint before large runs to avoid losing a whole timed-out batch.
- `pipeline/modal_exec.py`: 1 CPU, 4 GiB RAM, network blocked, 1-hour timeout, up to 64 containers. `pipeline/execution.py` explicitly says evaluator is **not a security sandbox** and executes candidate code in a subprocess. Network/resource/time limits reduce risk but do not make hostile code safe. Use public benchmark data only; do not upload private source or secrets; harden execution isolation before treating it as adversarial-code sandbox.
- Modal prompts/outputs leave local machine. No billing/credits or concurrency limits were checked in current session.

## What Has Been Tried (and Why It Failed / Limits)

1. **Stop Ollama service:** confirmed idle, then attempted `sudo -n systemctl stop ollama`; failed because sudo password is required. Service was verified still active. Do not claim it was stopped; do not ask user to send password.
2. **Thinking-on smoke:** 512- and 2,048-token caps ended with `done_reason=length`, before final code. The cap was consumed by thinking output.
3. **Prior Modal pilot (Oct 30, memory):** 300 tasks × 4 models × 3 repeats launched as background job `bnriuqt7j`; on resume Modal API lost DNS connectivity (`[Errno 11001] getaddrinfo failed`) and `runs/pilot/modal_timing.json` was absent. Do not assume that run completed.
4. **Cost estimate drift:** earlier Modal smoke billed $2.93 instead of an estimate below $1; thinking output and load time were drivers.

## Files in Play

| File | Why it matters |
| --- | --- |
| `Rencana_Week_8_Router_Coding_dan_Anggaran.md` | Main experiment sequence, model grid, cost estimates, Kaggle notes. |
| `Hasil_Feedback_Mentor.md` | Week 7 follow-up; prior smoke results and actual $2.93 bill. |
| `pipeline/modal_batch.py` | Modal model generation, model revisions/cache volumes, A10 allocation, 12-hour timeout. |
| `pipeline/modal_exec.py` | Network-blocked Modal code-execution workers and resource caps. |
| `pipeline/execution.py` | Candidate-code subprocess; explicitly not a security sandbox. |
| `pipeline/run.py` | Existing local matrix runner and run-output persistence behavior. |
| `pipeline/cli.py` | CLI entrypoints for experiments/evaluation. |
| `/home/mci/fazle/llm-routing-smoke/smoke-2026-11-22.md` | Verified local Ollama smoke details and limitations. |
| `runs/kurnia_modal/main/modal_timing.json` | Observed Week 7 timing anchor. |
| `runs/kurnia_modal/version_control/modal_timing.json` | Observed hybrid-4B timing anchor. |
| `runs/smoke_think/modal_timing.json` | Observed 8B-thinking timing anchor. |
| `runs/kurnia_modal/thinking_16k_balanced250/modal_timing.json` | Observed 1.7B-thinking timing anchor. |

No source-code files were modified in this chat. `HANDOFF.md` is a scratch briefing; do not commit it; remove after the next chat has picked it up.

## Next Steps

1. In next chat, read this file; do not launch Modal automatically.
2. Continue with baseline analysis from existing outputs first, including LLMRouterBench/RouterDC/RouteLLM comparisons and requested per-task metrics/LODO/truncation/gap decomposition.
3. For new generation, start with a bounded smoke/screen; shard and checkpoint outputs.
4. Keep Qwen3.5 and local Qwen coder as separately labelled challengers. Do not merge them into the Qwen3 seven-option grid without approval.
5. Ollama is still active on MCI; only the user can stop it without providing sudo credentials to the assistant: `sudo systemctl stop ollama`.

## Key Constraints

- User is Fasel; communicate in Indonesian, terse but clear.
- User wants to move to another KP and start a new chat.
- The current assistant does not run on Ollama; local smoke used the pre-existing Ollama service on MCI.
- No private code/secrets in cloud runs; model-generated code is untrusted.

## Memory Pointers

- `#5516` — Earlier Modal smoke completed; DS-1000 harness issue and actual sample stats.
- `#5521` — Earlier 300×4×3 Modal pilot launch.
- `#5522` — That prior pilot later lost Modal API connectivity; timing artifact absent.
- Useful searches: `LLM Routing Mas Kurnia Week 7 feedback baseline Modal Qwen router`; `MCI PC Ollama Qwen3.5 local smoke test workspace Fazle Modal`.
