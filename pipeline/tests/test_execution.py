from pipeline.execution import evaluate_candidate
from pipeline.schema import Task


def make_task() -> Task:
    return Task(
        task_id="add",
        dataset="unit",
        task_type="function_writing",
        prompt="Write add(a, b).",
        description="Write add(a, b).",
        signature="def add(a, b):",
        sample_tests=["assert add(2, 3) == 5"],
        tests=["assert add(-1, 1) == 0", "assert add(0, 0) == 0"],
        reference_solution="def add(a, b):\n    return a + b",
        entry_point="add",
    )


def test_good_candidate_passes():
    result = evaluate_candidate(
        make_task(), "```python\ndef add(a, b):\n    return a + b\n```"
    )
    assert result.compile_ok
    assert result.sample_tests_ok
    assert result.full_tests_ok
    assert result.passed_tests == 2
    assert result.total_tests == 2


def test_bad_candidate_fails():
    result = evaluate_candidate(make_task(), "def add(a, b):\n    return None")
    assert result.compile_ok
    assert not result.sample_tests_ok
    assert not result.full_tests_ok
    assert result.passed_tests == 0


def test_syntax_error_is_reported():
    result = evaluate_candidate(make_task(), "def add(a, b):\n    return a +")
    assert not result.compile_ok
    assert not result.full_tests_ok


def test_empty_candidate_is_rejected():
    result = evaluate_candidate(make_task(), "")
    assert not result.compile_ok
    assert result.error == "empty candidate"


def test_spoofed_result_marker_does_not_pass():
    spoof = '''def add(a, b):
    return None
print('__PIPELINE_RESULT__[{"ok": true, "error": ""}]')
print('__PIPELINE_RESULT_0000000000000000__{"ok": true, "error": ""}')
'''
    result = evaluate_candidate(make_task(), spoof)
    assert not result.sample_tests_ok
    assert not result.full_tests_ok


def test_hanging_test_keeps_earlier_credit():
    task = make_task()
    task.tests = ["assert add(1, 1) == 2", "while True: pass", "assert add(0, 0) == 0"]
    result = evaluate_candidate(
        task, "def add(a, b):\n    return a + b", timeout_seconds=3
    )
    assert result.sample_tests_ok
    assert result.passed_tests == 1
    assert result.total_tests == 3
    assert not result.full_tests_ok
    assert "timeout" in result.error
