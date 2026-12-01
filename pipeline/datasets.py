"""Dataset loading, validation, and a small synthetic demo set.

The synthetic set is not a scientific benchmark. It exists so the harness can
be exercised end-to-end without downloading or executing external datasets.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from .schema import TASK_TYPES, Task


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def load_tasks(path: str | Path) -> list[Task]:
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".jsonl":
        rows = read_jsonl(source)
    elif suffix == ".json":
        rows = json.loads(source.read_text(encoding="utf-8"))
    elif suffix == ".csv":
        rows = pd.read_csv(source).to_dict(orient="records")
    else:
        raise ValueError(f"unsupported task format: {source.suffix}")
    if not isinstance(rows, list):
        raise ValueError("task file must contain a list of records")
    return [Task.from_dict(row) for row in rows]


def save_tasks(path: str | Path, tasks: Iterable[Task]) -> None:
    write_jsonl(path, [task.to_dict() for task in tasks])


def _content_key(task: Task) -> str:
    text = f"{task.description or task.prompt}\n{task.signature}"
    return re.sub(r"\s+", " ", text).strip().lower()


def find_duplicates(tasks: Iterable[Task]) -> list[tuple[str, str]]:
    """Pairs (kept_id, duplicate_id) with the same normalised description + signature.

    Duplicates across datasets leak answers between CV folds and LODO splits.
    """
    # ponytail: exact match after whitespace/case folding; near-duplicates (e.g.
    # MBPP vs HumanEval rewrites) need embedding similarity on real data.
    first: dict[str, str] = {}
    pairs: list[tuple[str, str]] = []
    for task in tasks:
        key = _content_key(task)
        if key in first:
            pairs.append((first[key], task.task_id))
        else:
            first[key] = task.task_id
    return pairs


def dedup_tasks(tasks: list[Task]) -> tuple[list[Task], list[tuple[str, str]]]:
    pairs = find_duplicates(tasks)
    dropped = {duplicate for _, duplicate in pairs}
    return [task for task in tasks if task.task_id not in dropped], pairs


def validate_tasks(tasks: Iterable[Task]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for index, task in enumerate(tasks):
        if not task.task_id:
            errors.append(f"task {index}: missing task_id")
        if task.task_id in seen:
            errors.append(f"task {index}: duplicate task_id {task.task_id}")
        seen.add(task.task_id)
        if task.task_type not in TASK_TYPES:
            errors.append(f"task {task.task_id}: unknown task_type {task.task_type!r}")
        if not task.prompt.strip():
            errors.append(f"task {task.task_id}: empty prompt")
        if not task.tests:
            errors.append(f"task {task.task_id}: no full tests")
        if not task.sample_tests:
            errors.append(f"task {task.task_id}: no sample tests")
    return errors


def audit_tasks(tasks: Iterable[Task]) -> pd.DataFrame:
    rows = [
        {
            "task_id": task.task_id,
            "dataset": task.dataset,
            "task_type": task.task_type,
            "has_reference": bool(task.reference_solution),
            "n_sample_tests": len(task.sample_tests),
            "n_tests": len(task.tests),
        }
        for task in tasks
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return (
        frame.groupby(["dataset", "task_type"], dropna=False)
        .agg(
            tasks=("task_id", "count"),
            with_reference=("has_reference", "sum"),
            tests=("n_tests", "sum"),
        )
        .reset_index()
    )


def _task(
    task_id: str,
    dataset: str,
    task_type: str,
    description: str,
    signature: str,
    entry_point: str,
    solution: str,
    sample_tests: list[str],
    tests: list[str],
    difficulty: str = "easy",
) -> Task:
    prompt = (
        "You are given a software engineering task.\n\n"
        f"Task:\n{description}\n\n"
        f"Function signature:\n{signature}\n\n"
        "Constraints:\n"
        "- Write a complete, runnable Python solution.\n"
        "- Return only the code in one fenced code block.\n"
    )
    match = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", signature)
    if match:
        entry_point = match.group(1)
    return Task(
        task_id=task_id,
        dataset=dataset,
        task_type=task_type,
        prompt=prompt,
        description=description,
        signature=signature,
        entry_point=entry_point,
        reference_solution=solution,
        sample_tests=sample_tests,
        tests=tests,
        difficulty=difficulty,
    )


def make_synthetic_tasks() -> list[Task]:
    tasks: list[Task] = []

    function_specs = [
        (
            "add",
            "Write a function `add(a, b)` that returns the sum of two integers.",
            "def add(a, b):",
            "def add(a, b):\n    return a + b",
            ["assert add(2, 3) == 5"],
            [
                "assert add(-1, 1) == 0",
                "assert add(0, 0) == 0",
                "assert add(10, 5) == 15",
            ],
        ),
        (
            "reverse_string",
            "Write a function `reverse_string(s)` that returns the string reversed.",
            "def reverse_string(s):",
            "def reverse_string(s):\n    return s[::-1]",
            ["assert reverse_string('abc') == 'cba'"],
            [
                "assert reverse_string('') == ''",
                "assert reverse_string('a') == 'a'",
                "assert reverse_string('ab') == 'ba'",
            ],
        ),
        (
            "is_palindrome",
            "Write a function `is_palindrome(s)` that returns True when the string reads the same forwards and backwards.",
            "def is_palindrome(s):",
            "def is_palindrome(s):\n    return s == s[::-1]",
            ["assert is_palindrome('aba') is True"],
            [
                "assert is_palindrome('ab') is False",
                "assert is_palindrome('') is True",
                "assert is_palindrome('a') is True",
            ],
        ),
        (
            "factorial",
            "Write a function `factorial(n)` that returns n! for a non-negative integer n.",
            "def factorial(n):",
            "def factorial(n):\n    result = 1\n    for value in range(2, n + 1):\n        result *= value\n    return result",
            ["assert factorial(0) == 1"],
            [
                "assert factorial(1) == 1",
                "assert factorial(5) == 120",
                "assert factorial(6) == 720",
            ],
        ),
    ]
    algorithm_specs = [
        (
            "two_sum",
            "Write `two_sum(nums, target)` that returns the indices of the two numbers adding up to target. Assume exactly one solution.",
            "def two_sum(nums, target):",
            "def two_sum(nums, target):\n    seen = {}\n    for index, value in enumerate(nums):\n        need = target - value\n        if need in seen:\n            return [seen[need], index]\n        seen[value] = index\n    return []",
            ["assert two_sum([2, 7, 11, 15], 9) == [0, 1]"],
            [
                "assert two_sum([3, 2, 4], 6) == [1, 2]",
                "assert two_sum([3, 3], 6) == [0, 1]",
                "assert two_sum([1, 2], 3) == [0, 1]",
            ],
        ),
        (
            "max_subarray",
            "Write `max_subarray(nums)` that returns the maximum sum of a contiguous subarray.",
            "def max_subarray(nums):",
            "def max_subarray(nums):\n    best = current = nums[0]\n    for value in nums[1:]:\n        current = max(value, current + value)\n        best = max(best, current)\n    return best",
            ["assert max_subarray([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6"],
            [
                "assert max_subarray([1]) == 1",
                "assert max_subarray([-1, -2]) == -1",
                "assert max_subarray([5, -1, 5]) == 9",
            ],
        ),
        (
            "binary_search",
            "Write `binary_search(arr, target)` that returns the index of target in a sorted list, or -1 if absent.",
            "def binary_search(arr, target):",
            "def binary_search(arr, target):\n    low, high = 0, len(arr) - 1\n    while low <= high:\n        mid = (low + high) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            low = mid + 1\n        else:\n            high = mid - 1\n    return -1",
            ["assert binary_search([1, 2, 3], 2) == 1"],
            [
                "assert binary_search([1, 2, 3], 4) == -1",
                "assert binary_search([], 1) == -1",
                "assert binary_search([2], 2) == 0",
            ],
        ),
        (
            "merge_intervals",
            "Write `merge_intervals(intervals)` that merges overlapping intervals and returns them sorted by start.",
            "def merge_intervals(intervals):",
            "def merge_intervals(intervals):\n    if not intervals:\n        return []\n    ordered = sorted(intervals)\n    merged = [list(ordered[0])]\n    for start, end in ordered[1:]:\n        if start <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], end)\n        else:\n            merged.append([start, end])\n    return merged",
            ["assert merge_intervals([[1, 3], [2, 6]]) == [[1, 6]]"],
            [
                "assert merge_intervals([]) == []",
                "assert merge_intervals([[1, 2], [3, 4]]) == [[1, 2], [3, 4]]",
                "assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]",
            ],
        ),
    ]

    reasoning_specs = [
        (
            "reason_multiplication",
            "What is the value of `result` after this code?\n\n```python\nx = 3\ny = 4\nresult = x * y - 5\n```\n\nWrite `answer()` that returns the value.",
            "def answer():",
            "def answer():\n    return 7",
            ["assert answer() == 7"],
            [
                "assert isinstance(answer(), int)",
                "assert answer() == 3 * 4 - 5",
                "assert answer() != 12",
            ],
        ),
        (
            "reason_filter",
            "What is the value of `result` after this code?\n\n```python\ndata = [1, 2, 3, 4]\nresult = [x for x in data if x % 2 == 1]\n```\n\nWrite `answer()` that returns the value.",
            "def answer():",
            "def answer():\n    return [1, 3]",
            ["assert answer() == [1, 3]"],
            [
                "assert len(answer()) == 2",
                "assert 4 not in answer()",
                "assert answer()[0] == 1",
            ],
        ),
        (
            "reason_slice",
            "What is the value of `result` after this code?\n\n```python\ns = 'abcd'\nresult = s[1:3]\n```\n\nWrite `answer()` that returns the value.",
            "def answer():",
            "def answer():\n    return 'bc'",
            ["assert answer() == 'bc'"],
            [
                "assert len(answer()) == 2",
                "assert answer() != 'abc'",
                "assert answer()[0] == 'b'",
            ],
        ),
        (
            "reason_recursion",
            "What is the value of `result` after this code?\n\n```python\ndef f(n):\n    return 1 if n <= 1 else n * f(n - 1)\n\nresult = f(3)\n```\n\nWrite `answer()` that returns the value.",
            "def answer():",
            "def answer():\n    return 6",
            ["assert answer() == 6"],
            [
                "assert answer() == 3 * 2 * 1",
                "assert answer() > 5",
                "assert isinstance(answer(), int)",
            ],
        ),
    ]

    data_specs = [
        (
            "mean",
            "Write `mean(values)` that returns the arithmetic mean of a non-empty list of numbers.",
            "def mean(values):",
            "def mean(values):\n    return sum(values) / len(values)",
            ["assert abs(mean([1, 2, 3]) - 2.0) < 1e-9"],
            [
                "assert abs(mean([0]) - 0.0) < 1e-9",
                "assert abs(mean([2, 4]) - 3.0) < 1e-9",
                "assert abs(mean([-1, 1]) - 0.0) < 1e-9",
            ],
        ),
        (
            "median",
            "Write `median(values)` that returns the median of a non-empty list of numbers.",
            "def median(values):",
            "def median(values):\n    ordered = sorted(values)\n    n = len(ordered)\n    mid = n // 2\n    if n % 2:\n        return ordered[mid]\n    return (ordered[mid - 1] + ordered[mid]) / 2",
            ["assert median([1, 2, 3]) == 2"],
            [
                "assert median([1, 2]) == 1.5",
                "assert median([3]) == 3",
                "assert median([4, 1, 3, 2]) == 2.5",
            ],
        ),
        (
            "group_sum",
            "Write `group_sum(rows)` where rows is a list of dicts with keys 'group' and 'value'. Return a dict mapping each group to the sum of its values.",
            "def group_sum(rows):",
            "def group_sum(rows):\n    result = {}\n    for row in rows:\n        key = row['group']\n        result[key] = result.get(key, 0) + row['value']\n    return result",
            [
                "assert group_sum([{'group': 'a', 'value': 2}, {'group': 'a', 'value': 3}]) == {'a': 5}"
            ],
            [
                "assert group_sum([]) == {}",
                "assert group_sum([{'group': 'a', 'value': 1}, {'group': 'b', 'value': 2}]) == {'a': 1, 'b': 2}",
                "assert group_sum([{'group': 'x', 'value': -1}]) == {'x': -1}",
            ],
        ),
        (
            "normalize",
            "Write `normalize(values)` that min-max normalizes a non-empty list to [0, 1]. If all values are equal, return zeros.",
            "def normalize(values):",
            "def normalize(values):\n    low, high = min(values), max(values)\n    if high == low:\n        return [0.0 for _ in values]\n    return [(value - low) / (high - low) for value in values]",
            ["assert normalize([0, 10]) == [0.0, 1.0]"],
            [
                "assert normalize([5, 5]) == [0.0, 0.0]",
                "assert normalize([1, 3]) == [0.0, 1.0]",
                "assert abs(normalize([0, 5, 10])[1] - 0.5) < 1e-9",
            ],
        ),
    ]

    repair_specs = [
        (
            "fix_add",
            "The following function is supposed to add two numbers but returns the wrong result. Fix it.\n\n```python\ndef add(a, b):\n    return a - b\n```",
            "def add(a, b):",
            "def add(a, b):\n    return a + b",
            ["assert add(2, 3) == 5"],
            [
                "assert add(-1, 1) == 0",
                "assert add(0, 0) == 0",
                "assert add(10, 5) == 15",
            ],
        ),
        (
            "fix_count_vowels",
            "The following function counts lowercase vowels but fails on uppercase input. Fix it.\n\n```python\ndef count_vowels(s):\n    return sum(1 for c in s if c in 'aeiou')\n```",
            "def count_vowels(s):",
            "def count_vowels(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')",
            ["assert count_vowels('abc') == 1"],
            [
                "assert count_vowels('AEIOU') == 5",
                "assert count_vowels('') == 0",
                "assert count_vowels('xyz') == 0",
            ],
        ),
        (
            "fix_find_max",
            "The following function returns the first element instead of the maximum. Fix it.\n\n```python\ndef find_max(nums):\n    return nums[0]\n```",
            "def find_max(nums):",
            "def find_max(nums):\n    return max(nums)",
            ["assert find_max([1, 3, 2]) == 3"],
            [
                "assert find_max([5]) == 5",
                "assert find_max([-1, -2]) == -1",
                "assert find_max([2, 2, 1]) == 2",
            ],
        ),
        (
            "fix_factorial",
            "The following recursive factorial has no base case. Fix it.\n\n```python\ndef factorial(n):\n    return n * factorial(n - 1)\n```",
            "def factorial(n):",
            "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)",
            ["assert factorial(0) == 1"],
            [
                "assert factorial(1) == 1",
                "assert factorial(5) == 120",
                "assert factorial(6) == 720",
            ],
        ),
    ]

    groups = [
        ("function_writing", function_specs),
        ("algorithm", algorithm_specs),
        ("code_reasoning", reasoning_specs),
        ("data_science", data_specs),
        ("bug_fixing", repair_specs),
    ]
    datasets = ["synthetic_core", "synthetic_algo", "synthetic_data"]
    for task_type, specs in groups:
        for index, spec in enumerate(specs):
            name, description, signature, solution, sample_tests, tests = spec
            tasks.append(
                _task(
                    task_id=f"{task_type}-{name}",
                    dataset=datasets[index % len(datasets)],
                    task_type=task_type,
                    description=description,
                    signature=signature,
                    entry_point=name if name != "answer" else "answer",
                    solution=solution,
                    sample_tests=sample_tests,
                    tests=tests,
                    difficulty=["easy", "easy", "medium", "hard"][index],
                )
            )
    return tasks
