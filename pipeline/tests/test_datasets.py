from pipeline.datasets import dedup_tasks, find_duplicates
from pipeline.schema import Task


def _task(task_id: str, description: str, dataset: str = "d") -> Task:
    return Task(
        task_id=task_id,
        dataset=dataset,
        task_type="function_writing",
        prompt=description,
        description=description,
        signature="def f(x):",
    )


def test_duplicates_ignore_case_and_whitespace_across_datasets():
    tasks = [
        _task("a", "Return x plus one."),
        _task("b", "return  x plus\none.", dataset="other"),
        _task("c", "Return x minus one."),
    ]
    assert find_duplicates(tasks) == [("a", "b")]
    kept, pairs = dedup_tasks(tasks)
    assert [task.task_id for task in kept] == ["a", "c"]
    assert pairs == [("a", "b")]
