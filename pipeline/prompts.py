"""One prompt template for every dataset.

Standardising the surface form is a methodological requirement, not cosmetic:
otherwise a kNN router can identify the source dataset from its formatting and
exploit dataset-level difficulty instead of problem-level difficulty.
"""

from __future__ import annotations

import re

from .schema import TASK_TYPE_LABELS, Task


_TEMPLATE = """You are given a software engineering task.

Language: {language}

Task:
{description}
{signature_block}{examples_block}
Constraints:
- Write a complete, runnable {language} solution.
- Return only the code in one fenced code block.
"""


def render_prompt(task: Task, include_task_type: bool = False) -> str:
    description = (task.description or task.prompt).strip()
    signature_block = ""
    if task.signature.strip():
        signature_block = f"\nFunction signature:\n{task.signature.strip()}\n"
    examples_block = ""
    if task.examples.strip():
        examples_block = f"\nExamples:\n{task.examples.strip()}\n"
    task_type_block = ""
    if include_task_type:
        label = TASK_TYPE_LABELS.get(task.task_type, task.task_type)
        task_type_block = f"\nTask type: {label}\n"
    return (
        _TEMPLATE.format(
            language=task.language or "python",
            description=description,
            signature_block=signature_block + task_type_block,
            examples_block=examples_block,
        ).strip()
        + "\n"
    )


_CODE_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(text: str) -> str:
    """Return the longest fenced code block, or the whole text if unfenced."""
    if not text:
        return ""
    # Trim blank lines only: fragment tasks (function bodies) need their indent.
    blocks = [_trim(match.group(1)) for match in _CODE_FENCE.finditer(text)]
    if blocks:
        return max(blocks, key=len)
    stripped = _trim(text)
    if stripped.lstrip().lower().startswith("python\n"):
        stripped = _trim(stripped.lstrip().split("\n", 1)[1])
    return stripped


def _trim(code: str) -> str:
    lines = code.rstrip().splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines)


def strip_dataset_metadata(text: str) -> str:
    """Remove obvious dataset/split labels that would leak the source."""
    lines = []
    for line in str(text).splitlines():
        lowered = line.strip().lower()
        if lowered.startswith(("dataset:", "split:", "source:", "benchmark:")):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def estimate_tokens(text: str) -> int:
    """Cheap token estimate used only by the mock backend and fallbacks."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)
