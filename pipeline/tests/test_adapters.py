from dataclasses import replace

from pipeline.adapters import (
    _first_inputs_snippet,
    check_with_reference,
    cruxeval,
    humaneval_plus,
    mbpp_plus,
)
from pipeline.execution import evaluate_candidate

# Synthetic rows in the evalplus/humanevalplus and evalplus/mbppplus HF layout.
_ASSERTION = '''
def assertion(out, exp, atol):
    assert out == exp
'''

HE_ROW = {
    "task_id": "HumanEval/7",
    "entry_point": "double",
    "prompt": 'import math\n\n\ndef double(x: int) -> int:\n    """Return 2x.\n    >>> double(2)\n    4\n    """\n',
    "canonical_solution": "    return 2 * x\n",
    "test": _ASSERTION
    + "\n\ndef check(candidate):\n    inputs = [[2], [5], [-1], [100]]\n"
    "    results = [4, 10, -2, 200]\n"
    "    for i, (inp, exp) in enumerate(zip(inputs, results)):\n"
    "        assertion(candidate(*inp), exp, 0)\n",
}

MBPP_ROW = {
    "task_id": 9,
    "prompt": "Write a function to add one.",
    "code": "def add_one(x):\n  return x + 1\n",
    "test_imports": [],
    "test_list": ["assert add_one(1) == 2", "assert add_one(0) == 1"],
    "test": _ASSERTION
    + "\ninputs = [[1], [0], [41]]\nresults = [2, 1, 42]\n"
    "for i, (inp, exp) in enumerate(zip(inputs, results)):\n"
    "    assertion(add_one(*inp), exp, 0)\n",
}


def test_humaneval_plus_splits_docstring_and_uses_doctest_as_samples():
    (task,) = humaneval_plus([HE_ROW])
    assert task.task_id == "humaneval_plus/7"
    assert task.description.startswith("Return 2x.")
    assert '"""' not in task.signature and "def double(x: int) -> int:" in task.signature
    assert task.metadata["sample_source"] == "docstring"
    assert len(task.sample_tests) == 1 and "double(2)\n), (4), 0)" in task.sample_tests[0]
    good = evaluate_candidate(task, task.reference_solution)
    assert good.compile_ok and good.sample_tests_ok and good.full_tests_ok
    bad = evaluate_candidate(task, "def double(x):\n    return x + 2\n")
    assert bad.sample_tests_ok and not bad.full_tests_ok  # 2+2 == 2*2, plus inputs catch it


def test_mbpp_plus_uses_test_list_as_samples_and_finds_entry_point():
    (task,) = mbpp_plus([MBPP_ROW])
    assert task.task_id == "mbpp_plus/9" and task.entry_point == "add_one"
    assert task.signature == "def add_one(x):"
    assert task.examples == "assert add_one(1) == 2"
    assert len(task.sample_tests) == 2
    good = evaluate_candidate(task, task.reference_solution)
    assert good.sample_tests_ok and good.full_tests_ok


def test_first_inputs_snippet_keeps_only_leading_cases():
    snippet = _first_inputs_snippet(HE_ROW["test"], "check(double)", count=2)
    assert "inputs = [[2], [5]]" in snippet and "results = [4, 10]" in snippet
    assert snippet.rstrip().endswith("check(double)")


def test_first_inputs_snippet_handles_non_ascii_literals():
    # ast offsets are UTF-8 bytes; slicing by characters corrupted these lines.
    test = "inputs = [['é'], ['ü'], ['x']]\nresults = ['É', 'Ü', 'X']\n"
    snippet = _first_inputs_snippet(test, "", count=1)
    assert "inputs = [['é']]" in snippet and "results = ['É']" in snippet


def test_astral_characters_survive_the_test_runner():
    (task,) = mbpp_plus([MBPP_ROW])
    emoji = replace(task, sample_tests=["assert len('\U0001F600') == 1"], tests=[])
    assert evaluate_candidate(emoji, task.reference_solution).sample_tests_ok


def test_doctest_with_trailing_comment_compiles():
    row = dict(HE_ROW, prompt=HE_ROW["prompt"].replace(">>> double(2)", ">>> double(2)  # two"))
    (task,) = humaneval_plus([row])
    assert evaluate_candidate(task, task.reference_solution).sample_tests_ok


def test_check_with_reference_drops_wrong_examples_and_broken_tasks():
    (task,) = humaneval_plus([HE_ROW])
    wrong = replace(task, sample_tests=task.sample_tests + [task.sample_tests[0].replace("(4)", "(5)")])
    broken = replace(task, task_id="broken", reference_solution="def double(x):\n    return 0\n")
    kept, notes = check_with_reference([wrong, broken], workers=2)
    assert [t.task_id for t in kept] == [task.task_id]
    assert len(kept[0].sample_tests) == 1
    assert dict(notes)["broken"].startswith("dropped task")


CRUX_ROWS = [
    {"id": "sample_1", "code": "def f(a, b):\n    return a + b", "input": "2, 3", "output": "5"},
    {"id": "sample_2", "code": "def f(xs):\n    return sorted(xs)", "input": "[3, 1]", "output": "[1, 3]"},
]


def _run(task, answer):
    result = evaluate_candidate(task, f"```python\n{answer}\n```")
    return result.sample_tests_ok, result.full_tests_ok


def test_cruxeval_output_prediction_accepts_only_literals():
    tasks = {task.task_id: task for task in cruxeval(CRUX_ROWS)}
    out = tasks["cruxeval_o/1"]
    assert out.task_type == "code_reasoning" and out.dataset == "cruxeval_o"
    assert _run(out, out.reference_solution) == (True, True)
    assert _run(out, "ANSWER = 6") == (True, False)
    # Copying f and calling it is not a literal answer.
    assert _run(out, "def f(a, b):\n    return a + b\nANSWER = f(2, 3)") == (False, False)


def test_cruxeval_input_prediction_handles_one_and_many_arguments():
    tasks = {task.task_id: task for task in cruxeval(CRUX_ROWS)}
    many, one = tasks["cruxeval_i/1"], tasks["cruxeval_i/2"]
    assert _run(many, "ARGS = (1, 4)") == (True, True)  # any valid input counts
    assert _run(many, "ARGS = (1, 1)") == (True, False)
    assert _run(one, "ARGS = [1, 3]") == (True, True)
    assert _run(one, one.reference_solution) == (True, True)


def test_humaneval_fix_task_shares_group_with_humaneval_plus_twin():
    from pipeline.adapters import humaneval_fix

    row = {
        "task_id": "Python/7",
        "entry_point": "double",
        "declaration": "def double(x):\n",
        "buggy_solution": "    return x + 2\n",
        "canonical_solution": "    return 2 * x\n",
        "import": "",
        "test_setup": "",
        "example_test": "def check(double):\n    assert double(2) == 4\ncheck(double)\n",
        "test": "def check(double):\n    assert double(3) == 6\n",
        "bug_type": "operator misuse",
    }
    (fix,) = humaneval_fix([row])
    (plus,) = humaneval_plus([HE_ROW])
    assert fix.task_type == "bug_fixing" and fix.dataset == "humanevalfix"
    assert fix.metadata["group"] == plus.metadata["group"] == "humaneval/7"
    assert "return x + 2" in fix.description
    good = evaluate_candidate(fix, fix.reference_solution)
    assert good.sample_tests_ok and good.full_tests_ok
    buggy = evaluate_candidate(fix, row["declaration"] + row["buggy_solution"])
    assert buggy.sample_tests_ok and not buggy.full_tests_ok  # 2+2 == 2*2 again


def test_cruxeval_output_and_input_tasks_share_a_group():
    tasks = {task.task_id: task for task in cruxeval(CRUX_ROWS)}
    assert tasks["cruxeval_o/1"].metadata["group"] == tasks["cruxeval_i/1"].metadata["group"]


_DS_CONTEXT = '''
def generate_test_case(test_case_id):
    return [3, 1, 2], [1, 2, 3]


exec_context = r"""
xs = test_input
[insert]
"""


def test_execution(solution: str):
    code = exec_context.replace("[insert]", solution)
    test_input, expected = generate_test_case(1)
    env = {"test_input": test_input}
    exec(code, env)
    assert env["result"] == expected
'''

DS_ROW = {
    "prompt": "Problem:\nSort xs.\nA:\n<code>\nxs = [3, 1, 2]\n</code>\nresult = ... # put solution in this variable\nBEGIN SOLUTION\n<code>",
    "reference_code": "result = sorted(xs)\n",
    "code_context": _DS_CONTEXT,
    "metadata": {
        "problem_id": 5,
        "library": "Numpy",
        "perturbation_type": "Surface",
        "perturbation_origin_id": 2,
    },
}


def test_ds1000_runs_fragment_inside_benchmark_context():
    from pipeline.adapters import ds1000

    (task,) = ds1000([DS_ROW])
    assert task.task_type == "data_science" and task.metadata["group"] == "ds1000/2"
    assert "BEGIN SOLUTION" not in task.description and "<code>" not in task.description
    assert evaluate_candidate(task, "```python\nresult = sorted(xs)\n```").full_tests_ok
    assert not evaluate_candidate(task, "result = xs").full_tests_ok


def test_ds1000_function_body_keeps_indentation():
    from pipeline.adapters import ds1000

    row = dict(
        DS_ROW,
        code_context=DS_ROW["code_context"].replace(
            "xs = test_input\n[insert]\n", "def f(xs):\n[insert]\nresult = f(test_input)\n"
        ),
        reference_code="    out = sorted(xs)\n    return out\n",
    )
    (task,) = ds1000([row])
    assert "body of the function" in task.description
    fenced = "```python\n    out = sorted(xs)\n    return out\n```"
    assert evaluate_candidate(task, fenced).full_tests_ok


def _lcb_row(public, private, metadata="{}", starter=""):
    import base64
    import json
    import pickle
    import zlib

    packed = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(private)))).decode()
    return {
        "question_id": "abc1_a",
        "question_content": "Add two numbers.",
        "public_test_cases": json.dumps(public),
        "private_test_cases": packed,
        "metadata": metadata,
        "starter_code": starter,
        "platform": "atcoder",
        "difficulty": "easy",
        "contest_date": "2025-01-04T00:00:00",
    }


def test_livecodebench_stdin_task_runs_programs_with_buffered_input():
    from pipeline.adapters import live_codebench

    cases = [{"input": "1 2", "output": "3", "testtype": "stdin"}]
    hidden = [{"input": "4 5", "output": "9", "testtype": "stdin"}]
    (task,) = live_codebench([_lcb_row(cases, hidden)])
    assert task.task_type == "algorithm"
    good = "import sys\na, b = map(int, sys.stdin.buffer.read().split())\nprint(a + b)\n"
    result = evaluate_candidate(task, good)
    assert result.compile_ok and result.sample_tests_ok and result.full_tests_ok
    hardcoded = "input()\nprint(3)\n"
    result = evaluate_candidate(task, hardcoded)
    assert result.sample_tests_ok and not result.full_tests_ok


def test_livecodebench_functional_task_calls_solution_method():
    from pipeline.adapters import live_codebench

    cases = [{"input": "[1, 2]\n3", "output": "[1, 2, 3]", "testtype": "functional"}]
    row = _lcb_row(cases, [], metadata='{"func_name": "push"}', starter="class Solution:")
    (task,) = live_codebench([row])
    code = "from typing import *\nclass Solution:\n    def push(self, xs: List[int], x: int):\n        return xs + [x]\n"
    assert evaluate_candidate(task, code).full_tests_ok


def test_livecodebench_rejects_pickles_that_build_objects():
    import base64
    import pickle
    import zlib

    import pytest

    from pipeline.adapters import _private_cases

    payload = base64.b64encode(zlib.compress(pickle.dumps(ValueError("x")))).decode()
    with pytest.raises(pickle.UnpicklingError):
        _private_cases(payload)
