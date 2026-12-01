import pandas as pd

from pipeline.data_audit import hidden_count, split_groups
from pipeline.schema import Task


def _fix(shown: list[str], hidden: list[str]) -> Task:
    body = "\n".join(f"    assert f({a})" for a in shown + hidden)
    return Task(task_id="t", dataset="humanevalfix", task_type="bug_fixing", prompt="p",
                tests=[f"def check(f):\n{body}\ncheck(f)\n"])


def test_visible_cases_are_not_hidden():
    prompt = "Examples:\nassert f(1)\nassert f([2,3])\n"
    assert hidden_count(_fix(["1", "[2, 3]"], ["99"]), prompt) == (1, 3)
    assert hidden_count(_fix(["1"], []), prompt) == (0, 1)


def test_split_groups_detects_group_in_two_folds():
    frame = pd.DataFrame({"task_id": ["a", "b", "c"], "fold": [0, 1, 1],
                          "metadata": [{"group": "g"}, {"group": "g"}, {}]})
    assert split_groups(frame) == ["g"]
    assert split_groups(frame.assign(fold=[0, 0, 1])) == []
