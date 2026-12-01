from pipeline.prompts import extract_code, render_prompt, strip_dataset_metadata
from pipeline.schema import Task


def test_extract_fenced_code():
    text = "Here is the solution:\n\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
    assert extract_code(text) == "def add(a, b):\n    return a + b"


def test_extract_unfenced_code():
    assert (
        extract_code("def add(a, b):\n    return a + b")
        == "def add(a, b):\n    return a + b"
    )


def test_render_prompt_does_not_leak_dataset_name():
    task = Task(
        task_id="t1",
        dataset="secret_benchmark",
        task_type="function_writing",
        prompt="ignored",
        description="Write add(a, b).",
        signature="def add(a, b):",
    )
    prompt = render_prompt(task)
    assert "Write add(a, b)." in prompt
    assert "def add(a, b):" in prompt
    assert "secret_benchmark" not in prompt


def test_strip_dataset_metadata():
    text = "Dataset: HumanEval\nSplit: test\nWrite add(a, b)."
    assert strip_dataset_metadata(text) == "Write add(a, b)."
