"""Data audit: sample/full test sizes, hidden-test check, fold leakage, model pins.

python -m pipeline.data_audit  ->  runs/full2/data_audit.md
"""

from __future__ import annotations

import ast
import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .datasets import find_duplicates, load_tasks
from .evaluate import assign_folds, task_groups
from .prompts import render_prompt
from .schema import Task

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs" / "full2"
CHECKED = ("humaneval_plus", "mbpp_plus", "humanevalfix", "livecodebench")

SAMPLE_SOURCE = {
    "humaneval_plus": "docstring examples (>>> lines) in the prompt; else first 3 benchmark inputs",
    "mbpp_plus": "original MBPP test_list asserts (prompt shows the first one)",
    "humanevalfix": "example_test of HumanEvalPack (shown in the prompt)",
    "livecodebench": "public test cases (the Sample Input/Output in the statement)",
    "cruxeval_i": "format only: ARGS must be a Python literal",
    "cruxeval_o": "format only: ANSWER must be a Python literal",
    "ds1000": "format only: candidate code must be non-empty",
}


def _norm(text: str) -> str:
    """Drop whitespace and unify quotes, so f(1, 2) == f(1,2) and 'a' == "a"."""
    return re.sub(r"\s+", "", str(text)).replace('"', "'")


def _seg(_source: str, node: ast.AST) -> str:
    return ast.unparse(node)  # get_source_segment re-splits the source per call: too slow on big tests


def full_cases(task: Task) -> list[list[str]]:
    """Individual full-test cases, each a list of text fragments that must all
    appear in the prompt for the case to count as visible."""
    source = task.tests[0]
    tree = ast.parse(source)
    if task.dataset == "livecodebench":
        for node in ast.walk(tree):  # _check(json.loads('<cases>'), fn)
            if isinstance(node, ast.Call) and _seg(source, node.func) == "json.loads":
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and "testtype" in arg.value:
                    return [[c["input"], c["output"]] for c in json.loads(arg.value)]
        return []
    lists = {
        n.targets[0].id: n.value.elts
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.List)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in ("inputs", "results")
    }
    if "inputs" in lists and "results" in lists:  # EvalPlus: call args + expected value
        return [
            [",".join(_seg(source, a) for a in inp.elts), _seg(source, exp)]
            for inp, exp in zip(lists["inputs"], lists["results"])
        ]
    check = next(
        (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "check"), None
    )
    asserts = [n for n in (check.body if check else []) if isinstance(n, ast.Assert)]
    return [[_seg(source, n.test)] for n in asserts]  # HumanEvalFix: one assert = one case


def hidden_count(task: Task, prompt: str) -> tuple[int, int]:
    """(hidden, total): a case is visible if every fragment appears in the prompt."""
    text = _norm(prompt)
    cases = full_cases(task)
    if not cases:  # random or reference-compared test, no literal cases to look up
        return 1, 1
    hidden = sum(not all(_norm(frag) in text for frag in case) for case in cases)
    return hidden, len(cases)


def split_groups(folded: pd.DataFrame) -> list[str]:
    """Metadata groups that appear in more than one fold."""
    folds_per_group = folded.groupby(task_groups(folded))["fold"].nunique()
    return sorted(folds_per_group[folds_per_group > 1].index)


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def section_sizes(everything: list[Task], used: list[Task]) -> str:
    def key(t: Task) -> tuple[str, str]:
        return (t.dataset, t.task_type)

    def mean(tasks: list[Task], field: str) -> str:
        return f"{statistics.mean(len(getattr(t, field)) for t in tasks):.2f}" if tasks else "-"

    rows = []
    for k in sorted({key(t) for t in everything}):
        pool = [t for t in everything if key(t) == k]
        run = [t for t in used if key(t) == k]
        subset = "yes" if k[0] in CHECKED else "no (format check)"
        rows.append([*k, len(pool), len(run), mean(run or pool, "sample_tests"),
                     mean(run or pool, "tests"), SAMPLE_SOURCE.get(k[0], "?"), subset])
    note = (
        "`tests` is a list of snippets and each task keeps all its cases in one snippet, so the "
        "mean full tests is 1.00; section 2 counts cases inside the snippet. Sample tests are a "
        "subset of the full cases for HumanEval+ (docstring examples or the first 3 inputs), MBPP+ "
        "(test_list, which the plus tests include), HumanEvalFix (same asserts as example_test) "
        "and LiveCodeBench (public cases come first in the full test). For CRUXEval and DS-1000 "
        "the sample test only checks the answer format and is not a subset. Means use the "
        "audited task file."
    )
    head = ["dataset", "task_type", "tasks (all)", "tasks (audited)", "mean sample tests",
            "mean full tests", "sample test source", "sample subset of full?"]
    return "## 1. Sizes and sample tests\n\n" + table(head, rows) + "\n\n" + note


def section_hidden(used: list[Task]) -> str:
    rows, risky = [], []
    for name in CHECKED:
        ts = [t for t in used if t.dataset == name]
        results = [(t, *hidden_count(t, render_prompt(t))) for t in ts]
        none_hidden = [t.task_id for t, h, n in results if n and h == 0]
        risky += none_hidden
        rows.append([
            name, len(ts),
            f"{100 * sum(h > 0 for _, h, _ in results) / max(len(ts), 1):.1f}",
            statistics.median(h for _, h, _ in results) if results else "-",
            f"{statistics.mean(n for _, _, n in results):.1f}" if results else "-",
            len(none_hidden),
        ])
    rule = (
        "Rule: split each full test into cases (EvalPlus `inputs`/`results` pairs; one `assert` per "
        "case for HumanEvalFix; each public/private pair for LiveCodeBench). A case is visible if all "
        "its fragments (call arguments and expected value, or stdin and stdout) appear in the "
        "rendered prompt after removing whitespace and unifying quotes; otherwise it is hidden. "
        "A test with no literal cases (random inputs, or compared with a reference function) counts as 1 hidden "
        "case. Tiny literals (`1`, `N`, `True`) match any prompt, so the rule can overcount visibility; "
        "the all-visible list is therefore an upper bound and needs a manual look."
    )
    head = ["dataset", "tasks", "% tasks with >=1 hidden case", "median hidden",
            "mean cases", "tasks with all cases visible"]
    leaks = f"Tasks where ALL full cases are visible ({len(risky)}): " + (", ".join(risky) or "none")
    return "## 2. Hidden full tests (leak check)\n\n" + rule + "\n\n" + table(head, rows) + "\n\n" + leaks


def section_groups(used: list[Task]) -> str:
    folded = assign_folds(pd.DataFrame([t.to_dict() for t in used]), n_splits=5, seed=42)
    split = split_groups(folded)
    folded["group"] = task_groups(folded)
    sizes = folded["group"].value_counts()
    rows = [
        [d, len(f), f["group"].nunique(), int((f["group"].value_counts() > 1).sum())]
        for d, f in folded.groupby("dataset")
    ]
    fold_of = folded.set_index("task_id")["fold"]
    pairs = find_duplicates(used)
    cross = [(a, b) for a, b in pairs if fold_of[a] != fold_of[b]]
    return (
        "## 3. Group and duplicate leakage (assign_folds, n_splits=5, seed=42)\n\n"
        + table(["dataset", "tasks", "groups", "groups with >1 task"], rows)
        + f"\n\nTasks per fold: {folded['fold'].value_counts().sort_index().to_dict()}"
        + f"\n\nGroups: {len(sizes)} total, {int((sizes > 1).sum())} with more than one task; "
        f"groups spanning two or more folds: {len(split)}" + (f" ({split[:10]})" if split else "")
        + f"\n\nExact duplicate prompts (description + signature, case/space folded): {len(pairs)} pairs, "
        f"{len(cross)} of them across folds" + (f" ({cross[:10]})" if cross else "")
    )


def section_models() -> str:
    from .modal_batch import POOL  # imports modal; only needed for this table

    timing: dict[str, dict] = defaultdict(dict)
    for run in ("full1", "lcb2"):
        path = ROOT / "runs" / run / "modal_timing.json"
        if path.exists():
            for key, info in json.loads(path.read_text(encoding="utf-8")).items():
                timing[key][run] = info
    rows = []
    for key, (repo, revision, _, kwargs) in POOL.items():
        seen = timing.get(key, {})
        resolved = next((i["revision"] for i in seen.values()), None)
        gpus = ", ".join(f"{run}: {i['gpu']}" for run, i in seen.items()) or "not run"
        rev = revision or (f"{resolved} (resolved at run time, not pinned in POOL)" if resolved else "unknown")
        rows.append([key, repo, rev, gpus, kwargs or "-"])
    note = (
        "The main size comparison is Qwen3-1.7B, Qwen3-4B-Instruct-2507, and Qwen3-8B. "
        "Qwen3-4B (original) is a version control and should be run on the same balanced task "
        "subset as Qwen3-4B-Instruct-2507; it is not part of the main full-pool matrix."
    )
    head = ["key", "HF repo", "revision", "GPU (run)", "chat kwargs"]
    return "## 4. Models\n\n" + table(head, rows) + "\n\n" + note


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit benchmark tasks and split leakage.")
    parser.add_argument("--tasks", type=Path, default=RUN / "tasks.jsonl")
    parser.add_argument("--output", type=Path, default=RUN / "data_audit.md")
    args = parser.parse_args()
    everything = load_tasks(ROOT / "data" / "tasks.jsonl") + load_tasks(ROOT / "data" / "tasks_lcb.jsonl")
    used = load_tasks(args.tasks)
    report = "\n\n".join([
        f"# Data audit ({args.tasks})", section_sizes(everything, used),
        section_hidden(used), section_groups(used), section_models(),
    ]) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
