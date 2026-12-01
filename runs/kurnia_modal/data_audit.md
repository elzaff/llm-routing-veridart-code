# Data audit (runs\kurnia_modal\audit_pool.jsonl)

## 1. Sizes and sample tests

| dataset | task_type | tasks (all) | tasks (audited) | mean sample tests | mean full tests | sample test source | sample subset of full? |
|---|---|---|---|---|---|---|---|
| cruxeval_i | code_reasoning | 787 | 787 | 1.00 | 1.00 | format only: ARGS must be a Python literal | no (format check) |
| cruxeval_o | code_reasoning | 800 | 800 | 1.00 | 1.00 | format only: ANSWER must be a Python literal | no (format check) |
| ds1000 | data_science | 931 | 926 | 1.00 | 1.00 | format only: candidate code must be non-empty | no (format check) |
| humaneval_plus | function_writing | 163 | 163 | 1.55 | 1.00 | docstring examples (>>> lines) in the prompt; else first 3 benchmark inputs | yes |
| humanevalfix | bug_fixing | 163 | 163 | 1.00 | 1.00 | example_test of HumanEvalPack (shown in the prompt) | yes |
| livecodebench | algorithm | 134 | 134 | 1.00 | 1.00 | public test cases (the Sample Input/Output in the statement) | yes |
| mbpp_plus | function_writing | 377 | 377 | 3.10 | 1.00 | original MBPP test_list asserts (prompt shows the first one) | yes |

`tests` is a list of snippets and each task keeps all its cases in one snippet, so the mean full tests is 1.00; section 2 counts cases inside the snippet. Sample tests are a subset of the full cases for HumanEval+ (docstring examples or the first 3 inputs), MBPP+ (test_list, which the plus tests include), HumanEvalFix (same asserts as example_test) and LiveCodeBench (public cases come first in the full test). For CRUXEval and DS-1000 the sample test only checks the answer format and is not a subset. Means use the audited task file.

## 2. Hidden full tests (leak check)

Rule: split each full test into cases (EvalPlus `inputs`/`results` pairs; one `assert` per case for HumanEvalFix; each public/private pair for LiveCodeBench). A case is visible if all its fragments (call arguments and expected value, or stdin and stdout) appear in the rendered prompt after removing whitespace and unifying quotes; otherwise it is hidden. A test with no literal cases (random inputs, or compared with a reference function) counts as 1 hidden case. Tiny literals (`1`, `N`, `True`) match any prompt, so the rule can overcount visibility; the all-visible list is therefore an upper bound and needs a manual look.

| dataset | tasks | % tasks with >=1 hidden case | median hidden | mean cases | tasks with all cases visible |
|---|---|---|---|---|---|
| humaneval_plus | 163 | 100.0 | 976 | 746.0 | 0 |
| mbpp_plus | 377 | 100.0 | 107 | 106.6 | 0 |
| humanevalfix | 163 | 98.2 | 4 | 7.2 | 3 |
| livecodebench | 134 | 99.3 | 39.0 | 40.1 | 1 |

Tasks where ALL full cases are visible (4): humanevalfix/34, humanevalfix/104, humanevalfix/163, livecodebench/abc391_a

## 3. Group and duplicate leakage (assign_folds, n_splits=5, seed=42)

| dataset | tasks | groups | groups with >1 task |
|---|---|---|---|
| cruxeval_i | 787 | 787 | 0 |
| cruxeval_o | 800 | 800 | 0 |
| ds1000 | 926 | 216 | 181 |
| humaneval_plus | 163 | 163 | 0 |
| humanevalfix | 163 | 163 | 0 |
| livecodebench | 134 | 134 | 0 |
| mbpp_plus | 377 | 377 | 0 |

Tasks per fold: {0: 698, 1: 639, 2: 672, 3: 684, 4: 657}

Groups: 1691 total, 1130 with more than one task; groups spanning two or more folds: 0

Exact duplicate prompts (description + signature, case/space folded): 0 pairs, 0 of them across folds

## 4. Models

| key | HF repo | revision | GPU (run) | chat kwargs |
|---|---|---|---|---|
| qwen3-1.7b | Qwen/Qwen3-1.7B | 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e | full1: A10G, lcb2: A10G | {'enable_thinking': False} |
| qwen3-4b | Qwen/Qwen3-4B-Instruct-2507 | cdbee75f17c01a7cc42f958dc650907174af0554 | full1: A10G, lcb2: L4 | - |
| qwen3-4b-original | Qwen/Qwen3-4B | 1cfa9a7208912126459214e8b04321603b3df60c | not run | {'enable_thinking': False} |
| qwen3-8b | Qwen/Qwen3-8B | b968826d9c46dd6066d109eabc6255188de91218 | full1: A10G, lcb2: A10G | {'enable_thinking': False} |
| phi-4-mini | microsoft/Phi-4-mini-instruct | cfbefacb99257ffa30c83adab238a50856ac3083 (resolved at run time, not pinned in POOL) | full1: A10G, lcb2: A10G | - |
| qwen3.8-27b | Qwen/Qwen3.8-27B | 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 | full1: A100-80GB, lcb2: A100-80GB | {'enable_thinking': False} |

The main size comparison is Qwen3-1.7B, Qwen3-4B-Instruct-2507, and Qwen3-8B. Qwen3-4B (original) is a version control and should be run on the same balanced task subset as Qwen3-4B-Instruct-2507; it is not part of the main full-pool matrix.
