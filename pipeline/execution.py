"""Execution-based evaluation for Python software tasks.

This module is intentionally small and dependency-free. It is adequate for a
local research harness, but it is NOT a security sandbox. Run untrusted model
output inside Docker/gVisor or a dedicated worker before using it on a shared
machine.

Hardening is limited to accidental or lazy gaming of the grader: results are
tagged with a per-run random marker the candidate cannot know in advance, and
each test reports as it finishes so one hanging test keeps earlier credit.
"""

from __future__ import annotations

import json
import secrets
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from .prompts import extract_code
from .schema import ExecutionResult, Task


_RUNNER = r"""
import json

# json.loads, not a Python literal: JSON escapes astral chars as surrogate pairs.
TESTS = json.loads({tests!r})
for index, snippet in enumerate(TESTS):
    try:
        exec(compile(snippet, f"<test_{{index}}>", "exec"), globals())
        row = {{"ok": True, "error": ""}}
    except Exception as exc:
        row = {{"ok": False, "error": repr(exc)}}
    print({marker!r} + json.dumps(row), flush=True)
"""


def compile_candidate(code: str, fragment: bool = False) -> tuple[bool, str]:
    if fragment:
        # A fragment may be a function body (indented, with return), so check it
        # as the body of a dummy function.
        code = "def __candidate__():\n" + textwrap.indent(textwrap.dedent(code), "    ")
    try:
        compile(code, "<candidate>", "exec")
        return True, ""
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"


def _text(value: str | bytes | None) -> str:
    # TimeoutExpired carries bytes even when the run used text=True.
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def _parse_rows(stdout: str, marker: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in stdout.splitlines():
        start = line.find(marker)
        if start < 0:
            continue
        try:
            row = json.loads(line[start + len(marker) :])
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("ok"), bool):
            rows.append(row)
    return rows


def _run_snippets(
    solution: str,
    snippets: list[str],
    timeout_seconds: float,
    workdir: Path,
    candidate_as_text: bool = False,
) -> tuple[list[dict[str, object]], str]:
    if not snippets:
        return [], ""
    marker = f"__PIPELINE_RESULT_{secrets.token_hex(8)}__"
    runner = _RUNNER.format(tests=json.dumps(snippets), marker=marker)
    if candidate_as_text:
        # Fragment tasks (DS-1000): tests splice the candidate into their own
        # context, so it is handed over as the string CANDIDATE, not executed here.
        script = f"import json\nCANDIDATE = json.loads({json.dumps(solution)!r})\n\n{runner}"
    else:
        script = solution.rstrip() + "\n\n" + runner
    path = workdir / "candidate.py"
    path.write_text(script, encoding="utf-8")
    note = ""
    try:
        # -E/-P: ignore PYTHON* env vars and keep the script dir off sys.path, but
        # (unlike -I) keep user site-packages, where pandas' deps may live.
        completed = subprocess.run(
            [sys.executable, "-E", "-P", str(path)],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
        stdout, stderr, returncode = (
            completed.stdout or "",
            completed.stderr or "",
            completed.returncode,
        )
    except subprocess.TimeoutExpired as exc:
        stdout, stderr, returncode = _text(exc.stdout), _text(exc.stderr), None
        note = f"timeout after {timeout_seconds:g}s"

    rows = _parse_rows(stdout, marker)[: len(snippets)]
    missing = len(snippets) - len(rows)
    if missing and not note:
        tail = (stderr or stdout)[-800:]
        note = f"process exit {returncode}: {tail}"
    reason = "timeout" if returncode is None else "no result"
    rows += [{"ok": False, "error": reason} for _ in range(missing)]
    return rows, note


def evaluate_candidate(
    task: Task,
    output: str,
    timeout_seconds: float = 10.0,
    workdir: str | Path | None = None,
) -> ExecutionResult:
    """Compile and execute a candidate solution against sample and full tests."""
    code = extract_code(output)
    if not code.strip():
        return ExecutionResult(
            compile_ok=False,
            sample_tests_ok=False,
            full_tests_ok=False,
            passed_tests=0,
            total_tests=len(task.tests),
            sample_passed=0,
            sample_total=len(task.sample_tests),
            error="empty candidate",
        )

    # Whole programs may use `from x import *`, which is illegal inside a function.
    fragment = bool(task.metadata.get("candidate_as_text")) and not task.metadata.get(
        "module_compile"
    )
    compile_ok, compile_error = compile_candidate(code, fragment=fragment)
    if not compile_ok:
        return ExecutionResult(
            compile_ok=False,
            sample_tests_ok=False,
            full_tests_ok=False,
            passed_tests=0,
            total_tests=len(task.tests),
            sample_passed=0,
            sample_total=len(task.sample_tests),
            error=compile_error,
        )

    sample_snippets = list(task.sample_tests)
    test_snippets = list(task.tests)
    with tempfile.TemporaryDirectory(prefix="route-eval-") as temp:
        base = Path(workdir) if workdir else Path(temp)
        base.mkdir(parents=True, exist_ok=True)
        # Tasks may ask for a longer floor (e.g. heavy torch/tensorflow imports).
        floor = float(task.metadata.get("min_timeout_seconds", 0) or 0)
        rows, run_error = _run_snippets(
            code,
            sample_snippets + test_snippets,
            max(timeout_seconds, floor),
            base,
            candidate_as_text=bool(task.metadata.get("candidate_as_text")),
        )

    sample_rows = rows[: len(sample_snippets)]
    test_rows = rows[len(sample_snippets) :]
    sample_passed = sum(1 for row in sample_rows if row.get("ok"))
    test_passed = sum(1 for row in test_rows if row.get("ok"))
    sample_total = len(sample_snippets)
    test_total = len(test_snippets)
    sample_ok = sample_total == 0 or sample_passed == sample_total
    full_ok = test_total > 0 and test_passed == test_total
    if test_total == 0:
        full_ok = compile_ok and sample_ok
    errors = [row.get("error", "") for row in rows if not row.get("ok")]
    error = "; ".join(str(item) for item in errors if item)[:800]
    if run_error:
        error = (error + "; " if error else "") + run_error
    return ExecutionResult(
        compile_ok=True,
        sample_tests_ok=sample_ok,
        full_tests_ok=full_ok,
        passed_tests=test_passed,
        total_tests=test_total,
        sample_passed=sample_passed,
        sample_total=sample_total,
        error=error,
    )
