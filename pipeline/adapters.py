"""Dataset adapters: benchmark rows -> uniform ``Task`` records.

Each adapter strips the source's own formatting into description / signature /
examples so ``render_prompt`` shows every dataset in the same template.

EvalPlus (Apache-2.0), rows as served by the Hugging Face datasets
``evalplus/humanevalplus`` and ``evalplus/mbppplus`` (see
``data/download_benchmark.py``). Their ``test`` field is self-contained: helper
``assertion`` plus literal ``inputs`` / ``results`` lists.
"""

from __future__ import annotations

import ast
import base64
import doctest
import io
import json
import pickle
import re
import textwrap
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Iterable

from .execution import evaluate_candidate
from .schema import Task

SAMPLE_INPUTS = 3


def _first_inputs_snippet(test: str, call: str, count: int = SAMPLE_INPUTS) -> str:
    """Rewrite the test so ``inputs`` / ``results`` keep only their first items.

    EvalPlus lists the original (base) inputs before the generated (plus) ones,
    so the first items are the benchmark's own public cases.
    """
    tree = ast.parse(test)
    # ast column offsets count UTF-8 bytes, so splice on the encoded text.
    raw = test.encode("utf-8")
    offsets = [0]
    for line in raw.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))

    def position(lineno: int, col: int) -> int:
        return offsets[lineno - 1] + col

    edits = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"inputs", "results"}
            and isinstance(node.value, ast.List)
        ):
            items = [ast.get_source_segment(test, item) for item in node.value.elts]
            replacement = "[" + ", ".join(items[:count]) + "]"
            start = position(node.value.lineno, node.value.col_offset)
            end = position(node.value.end_lineno, node.value.end_col_offset)
            edits.append((start, end, replacement.encode("utf-8")))
    for start, end, replacement in sorted(edits, reverse=True):
        raw = raw[:start] + replacement + raw[end:]
    test = raw.decode("utf-8")
    return test.rstrip() + ("\n" + call if call else "") + "\n"


def _split_humaneval_prompt(prompt: str, entry_point: str) -> tuple[str, str]:
    """Return (docstring, code without the docstring) for the entry function."""
    tree = ast.parse(prompt)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == entry_point:
            doc = ast.get_docstring(node) or ""
            body = node.body[0] if node.body else None
            if doc and isinstance(body, ast.Expr):
                lines = prompt.splitlines()
                kept = lines[: body.lineno - 1] + lines[body.end_lineno :]
                return doc.strip(), "\n".join(kept).strip()
            return doc.strip(), prompt.strip()
    return "", prompt.strip()


def _is_expression(text: str) -> bool:
    try:
        ast.parse(text, mode="eval")
        return True
    except SyntaxError:
        return False


def _doctest_samples(docstring: str, preamble: str) -> list[str]:
    snippets = []
    try:
        examples = doctest.DocTestParser().get_examples(docstring)
    except ValueError:  # malformed doctest indentation in a few HumanEval prompts
        return []
    for example in examples:
        source, want = example.source.strip(), example.want.strip()
        # Skip examples whose expected output is not a Python literal (printed text).
        if want and _is_expression(source) and _is_expression(want):
            # Newlines keep a trailing "# comment" in the example from eating the call.
            snippets.append(f"{preamble}\nassertion((\n{source}\n), ({want}), 0)\n")
    return snippets


def humaneval_plus(rows: Iterable[dict]) -> list[Task]:
    tasks = []
    for row in rows:
        entry = row["entry_point"]
        prompt = row["prompt"]
        test = row["test"]
        description, signature = _split_humaneval_prompt(prompt, entry)
        preamble = test.split("def check(", 1)[0].strip()
        # Public tests = the docstring examples the model sees; fall back to the
        # first benchmark inputs when a docstring has no doctest-style examples.
        samples = _doctest_samples(description, preamble)
        sample_source = "docstring"
        if not samples:
            samples = [_first_inputs_snippet(test, f"check({entry})")]
            sample_source = "first_inputs"
        number = str(row["task_id"]).split("/")[-1]
        tasks.append(
            Task(
                task_id=f"humaneval_plus/{number}",
                dataset="humaneval_plus",
                task_type="function_writing",
                prompt=prompt,
                description=description,
                signature=signature,
                sample_tests=samples,
                tests=[test.rstrip() + f"\ncheck({entry})\n"],
                reference_solution=prompt + row["canonical_solution"],
                entry_point=entry,
                metadata={
                    "source_task_id": row["task_id"],
                    "sample_source": sample_source,
                    "group": f"humaneval/{number}",
                },
            )
        )
    return tasks


_MBPP_CALL = re.compile(r"assertion\((\w+)\(\*inp\)")


def mbpp_plus(rows: Iterable[dict]) -> list[Task]:
    tasks = []
    for row in rows:
        test = row["test"]
        match = _MBPP_CALL.search(test)
        if match is None:
            raise ValueError(f"mbpp_plus {row['task_id']}: cannot find entry point")
        entry = match.group(1)
        code = textwrap.dedent(row["code"]).strip()
        signature = next(
            (
                line.strip()
                for line in code.splitlines()
                if line.strip().startswith(f"def {entry}(")
            ),
            "",
        )
        imports = "\n".join(row.get("test_imports") or [])
        public = list(row.get("test_list") or [])
        samples = [f"{imports}\n{case}\n".lstrip() for case in public]
        tasks.append(
            Task(
                task_id=f"mbpp_plus/{row['task_id']}",
                dataset="mbpp_plus",
                task_type="function_writing",
                prompt=row["prompt"],
                description=row["prompt"].strip(),
                signature=signature,
                # MBPP shows one public assert in the prompt; all of them are sample tests.
                examples=public[0] if public else "",
                sample_tests=samples,
                tests=[test.rstrip() + "\n"],
                reference_solution=code,
                entry_point=entry,
                metadata={"source_task_id": row["task_id"], "sample_source": "test_list"},
            )
        )
    return tasks


# CRUXEval (MIT), rows from the HF dataset ``cruxeval-org/cruxeval``:
# code (a function f), input (call arguments as source text), output (literal).
# The model answers with a literal assignment; the tests read that assignment
# from the candidate file and reject anything that is not a Python literal, so
# copying f and calling it does not count.
_READ_LITERAL = '''import ast as _ast


def _literal(name):
    tree = _ast.parse(open(__file__, encoding="utf-8").read())
    values = [
        node.value
        for node in tree.body
        if isinstance(node, _ast.Assign)
        and any(isinstance(t, _ast.Name) and t.id == name for t in node.targets)
    ]
    assert values, f"missing {name} = <literal>"
    return _ast.literal_eval(values[-1])
'''


def _call_arity(code: str, arguments: str) -> int:
    call = ast.parse(f"f({arguments})", mode="eval").body
    if not isinstance(call, ast.Call) or call.keywords:
        raise ValueError("keyword arguments are not supported")
    return len(call.args)


def cruxeval(rows: Iterable[dict]) -> list[Task]:
    """Two code-reasoning tasks per row: predict the output (O) or an input (I)."""
    tasks = []
    for row in rows:
        code, arguments, output = row["code"].strip(), row["input"], row["output"]
        number = str(row["id"]).split("_")[-1]
        arity = _call_arity(code, arguments)
        listing = f"```python\n{code}\n```"
        tasks.append(
            Task(
                task_id=f"cruxeval_o/{number}",
                dataset="cruxeval_o",
                task_type="code_reasoning",
                prompt=f"{code}\nassert f({arguments}) == ??",
                description=(
                    f"Predict the exact value returned by f({arguments}) for the "
                    "function below, by reasoning about the code. Do not repeat, "
                    "call or rewrite f. Answer with a single line `ANSWER = <value>`, "
                    "where <value> is a Python literal.\n\n" + listing
                ),
                sample_tests=[_READ_LITERAL + '\n_literal("ANSWER")\n'],
                tests=[_READ_LITERAL + f'\nassert _literal("ANSWER") == ({output})\n'],
                reference_solution=f"ANSWER = {output}",
                metadata={
                    "source_task_id": row["id"],
                    "sample_source": "format_only",
                    "group": f"cruxeval/{number}",
                },
            )
        )
        if arity == 1:
            shape = "the argument's value"
            call, reference = "f(_args)", f"ARGS = {arguments}"
        else:
            shape = f"a tuple of the {arity} positional arguments"
            call, reference = "f(*_args)", f"ARGS = ({arguments})"
        tasks.append(
            Task(
                task_id=f"cruxeval_i/{number}",
                dataset="cruxeval_i",
                task_type="code_reasoning",
                prompt=f"{code}\nassert f(??) == {output}",
                description=(
                    f"Find arguments for which the function below returns {output}. "
                    f"f takes {arity} argument(s) in this call. Do not repeat or "
                    f"rewrite f. Answer with a single line `ARGS = <value>`, where "
                    f"<value> is {shape}, written as a Python literal.\n\n" + listing
                ),
                sample_tests=[_READ_LITERAL + '\n_literal("ARGS")\n'],
                tests=[
                    _READ_LITERAL
                    + f'\n\n{code}\n\n_args = _literal("ARGS")\nassert {call} == ({output})\n'
                ],
                reference_solution=reference,
                metadata={
                    "source_task_id": row["id"],
                    "sample_source": "format_only",
                    "group": f"cruxeval/{number}",
                },
            )
        )
    return tasks


def humaneval_fix(rows: Iterable[dict]) -> list[Task]:
    """HumanEvalFix (HumanEvalPack ``python`` config, MIT): repair a buggy function.

    The model sees the buggy code and the public example tests, as in the
    HumanEvalFixTests setting. Each task shares its ``group`` with the matching
    HumanEval+ task, so CV folds and LODO keep the twin out of training.
    """
    tasks = []
    for row in rows:
        entry = row["entry_point"]
        number = str(row["task_id"]).split("/")[-1]
        setup = "\n".join(part for part in (row.get("import", ""), row.get("test_setup", "")) if part.strip())
        buggy = (setup + "\n" + row["declaration"] + row["buggy_solution"]).strip()
        example = row["example_test"].strip()
        tasks.append(
            Task(
                task_id=f"humanevalfix/{number}",
                dataset="humanevalfix",
                task_type="bug_fixing",
                prompt=row["declaration"] + row["buggy_solution"],
                description=(
                    f"The function `{entry}` below has a bug and fails its tests. "
                    "Return the complete corrected function.\n\n"
                    f"```python\n{buggy}\n```"
                ),
                examples=example,
                sample_tests=[f"{setup}\n{example}\n".lstrip()],
                tests=[f"{setup}\n{row['test'].strip()}\ncheck({entry})\n".lstrip()],
                reference_solution=(setup + "\n" + row["declaration"] + row["canonical_solution"]).strip(),
                entry_point=entry,
                metadata={
                    "source_task_id": row["task_id"],
                    "sample_source": "example_test",
                    "group": f"humaneval/{number}",
                    "bug_type": row.get("bug_type", ""),
                },
            )
        )
    return tasks


_DS_EXEC_CONTEXT = re.compile(r'exec_context = r?"""(.*?)"""', re.DOTALL)
_DS_HEAVY = {"Tensorflow", "Pytorch"}


def _inserts_into_function(code_context: str) -> bool:
    # [insert] right under a "def ...:" line means the answer is a function body.
    match = _DS_EXEC_CONTEXT.search(code_context)
    if match is None:
        return False
    lines = match.group(1).splitlines()
    index = next(i for i, line in enumerate(lines) if "[insert]" in line)
    previous = [line for line in lines[:index] if line.strip()]
    return bool(previous) and previous[-1].rstrip().endswith(":")


def ds1000(rows: Iterable[dict]) -> list[Task]:
    """DS-1000 (CC BY-SA 4.0), HF ``xlangai/DS-1000``: data-science code fragments.

    The answer is a fragment spliced into the problem's ``exec_context`` at
    ``[insert]``, so tasks set ``candidate_as_text`` and the test calls the
    benchmark's own ``test_execution`` (and ``test_string`` when present).
    Perturbations of one problem share ``group`` = its origin id.
    """
    tasks = []
    for row in rows:
        meta = row["metadata"]
        context = row["code_context"]
        body = _inserts_into_function(context)
        text = row["prompt"].replace("BEGIN SOLUTION", "").rstrip()
        text = text.removesuffix("<code>").rstrip()
        text = text.replace("<code>", "```python").replace("</code>", "```")
        # Match the instruction to how this prompt marks the answer slot.
        if body or "### BEGIN SOLUTION" in row["prompt"]:
            where = "the body of the function shown above (indented, ending with its return)"
        elif "put solution in this variable" in row["prompt"]:
            where = "the code that sets the variable marked `# put solution in this variable` (e.g. `result = ...`)"
        elif "SOLUTION START" in row["prompt"]:
            where = "the code that comes after `# SOLUTION START`"
        else:
            where = "the code that completes the code above"
        description = (
            f"{text}\n\nWrite only {where}. It runs right after the given setup "
            "code, with that code's variables already defined; do not repeat the "
            "setup or add explanations."
        )
        fit = "_code = _tw.indent(_code, '    ')\n" if body else ""
        check = (
            "import matplotlib\nmatplotlib.use('Agg')\n"
            if meta["library"] == "Matplotlib"
            else ""
        )
        check += f"{context}\n\nimport textwrap as _tw\n_code = _tw.dedent(CANDIDATE)\n{fit}"
        check += "test_execution(_code)\n"
        if "def test_string" in context:
            check += "test_string(_code)\n"
        tasks.append(
            Task(
                task_id=f"ds1000/{meta['problem_id']}",
                dataset="ds1000",
                task_type="data_science",
                prompt=row["prompt"],
                description=description,
                # No public examples beyond the prompt: the sample test only checks
                # that the fragment is non-empty, like CRUXEval's format check.
                sample_tests=["assert CANDIDATE.strip()\n"],
                tests=[check],
                reference_solution=row["reference_code"],
                metadata={
                    "source_task_id": meta["problem_id"],
                    "sample_source": "format_only",
                    "group": f"ds1000/{meta['perturbation_origin_id']}",
                    "library": meta["library"],
                    "perturbation_type": meta["perturbation_type"],
                    "candidate_as_text": True,
                    "min_timeout_seconds": 90 if meta["library"] in _DS_HEAVY else 30,
                },
            )
        )
    return tasks


class _LiteralUnpickler(pickle.Unpickler):
    """LiveCodeBench packs tests with pickle; refuse anything but plain values."""

    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def _private_cases(text: str) -> list[dict]:
    try:
        return json.loads(text)
    except ValueError:
        raw = zlib.decompress(base64.b64decode(text.encode("utf-8")))
        return json.loads(_LiteralUnpickler(io.BytesIO(raw)).load())


_LCB_HELPERS = """
import contextlib, io, json, sys


def _run_stdin(code, given):
    captured = io.StringIO()
    previous = sys.stdin
    sys.stdin = io.TextIOWrapper(io.BytesIO(given.encode("utf-8")), encoding="utf-8")
    try:
        with contextlib.redirect_stdout(captured):
            try:
                exec(compile(code, "<candidate>", "exec"), {"__name__": "__main__"})
            except SystemExit:
                pass
    finally:
        sys.stdin = previous
    return captured.getvalue()


def _run_function(code, name, given):
    prelude = "from typing import *\\nimport bisect, collections, functools, heapq, itertools, math\\n"
    space = {"__name__": "__solution__"}
    exec(compile(prelude + code, "<candidate>", "exec"), space)
    arguments = [json.loads(line) for line in given.split("\\n")]
    return getattr(space["Solution"](), name)(*arguments)


def _check(cases, name):
    for case in cases:
        if case["testtype"] == "stdin":
            assert _run_stdin(CANDIDATE, case["input"]).split() == case["output"].split()
        else:
            result = _run_function(CANDIDATE, name, case["input"])
            assert json.loads(json.dumps(result)) == json.loads(case["output"])
"""


def _lcb_snippet(cases: list[dict], function: str) -> str:
    return f"{_LCB_HELPERS}\n_check(json.loads({json.dumps(cases)!r}), {function!r})\n"


def live_codebench(rows: Iterable[dict], max_test_bytes: int = 1_000_000) -> list[Task]:
    """LiveCodeBench (CC), raw ``testN.jsonl`` rows: contest problems with dates.

    The answer is a whole program (stdin problems) or a ``Solution`` class
    (LeetCode), run per test case by a helper, so tasks use ``candidate_as_text``.
    The benchmark ships no solutions, so ``convert`` needs ``--no-check``.
    """
    # ponytail: drops tasks whose tests exceed max_test_bytes to keep tasks.jsonl
    # small; store tests in separate files if the largest-input problems matter.
    tasks = []
    for row in rows:
        public = json.loads(row["public_test_cases"])
        private = _private_cases(row["private_test_cases"])
        if len(json.dumps(public)) + len(json.dumps(private)) > max_test_bytes:
            continue
        function = json.loads(row.get("metadata") or "{}").get("func_name", "")
        style = (
            "Implement the method of the `Solution` class in the starter code."
            if function
            else "Read from standard input and write the answer to standard output."
        )
        description = f"{row['question_content'].strip()}\n\n{style}"
        tasks.append(
            Task(
                task_id=f"livecodebench/{row['question_id']}",
                dataset="livecodebench",
                task_type="algorithm",
                prompt=row["question_content"],
                description=description,
                signature=row.get("starter_code", ""),
                sample_tests=[_lcb_snippet(public, function)],
                tests=[_lcb_snippet(public + private, function)],
                difficulty=row.get("difficulty", ""),
                metadata={
                    "source_task_id": row["question_id"],
                    "sample_source": "public_tests",
                    "platform": row.get("platform", ""),
                    "contest_date": row.get("contest_date", ""),
                    "candidate_as_text": True,
                    "module_compile": True,
                    "min_timeout_seconds": 30,
                },
            )
        )
    return tasks


ADAPTERS = {
    "live_codebench": live_codebench,
    "humaneval_plus": humaneval_plus,
    "mbpp_plus": mbpp_plus,
    "cruxeval": cruxeval,
    "humanevalfix": humaneval_fix,
    "ds1000": ds1000,
}


def _check_one(task: Task, timeout_seconds: float) -> tuple[Task | None, str]:
    reference = task.reference_solution
    full = evaluate_candidate(
        replace(task, sample_tests=[]), reference, timeout_seconds=timeout_seconds
    )
    if not full.full_tests_ok:
        return None, f"dropped task: reference fails full tests ({full.error[:120]})"

    def passes(snippet: str) -> bool:
        probe = replace(task, sample_tests=[snippet], tests=[])
        return evaluate_candidate(probe, reference, timeout_seconds=timeout_seconds).sample_tests_ok

    kept = [snippet for snippet in task.sample_tests if passes(snippet)]
    note = ""
    if len(kept) < len(task.sample_tests):
        note = f"dropped {len(task.sample_tests) - len(kept)} sample test(s) the reference fails"
    if not kept and task.dataset == "humaneval_plus":
        fallback = _first_inputs_snippet(task.tests[0], "")
        if passes(fallback):
            kept = [fallback]
            task.metadata["sample_source"] = "first_inputs"
    if not kept:
        return None, "dropped task: no sample test passes with the reference"
    return replace(task, sample_tests=kept), note


def check_with_reference(
    tasks: list[Task], timeout_seconds: float = 120.0, workers: int = 8
) -> tuple[list[Task], list[tuple[str, str]]]:
    """Run each reference solution; drop broken samples and broken tasks.

    A sample test the reference fails (e.g. a wrong docstring example) would make
    the Step-5 verifier reject correct code, and a task whose reference fails its
    full tests has no trustworthy label.
    """
    kept: list[Task] = []
    notes: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(lambda task: _check_one(task, timeout_seconds), tasks)
        for task, (checked, note) in zip(tasks, results):
            if checked is not None:
                kept.append(checked)
            if note:
                notes.append((task.task_id, note))
    return kept, notes
