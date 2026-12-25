"""Run the existing full-test grader in a disposable Linux Docker container."""

from __future__ import annotations

import json
import subprocess
from functools import cache
from pathlib import Path
from uuid import uuid4

from .schema import Task


class GradingInfrastructureError(RuntimeError):
    """Docker or the grading worker failed to deliver a verdict."""


_IMAGE = "python:3.12-slim"
_DOCKER_TIMEOUT_SECONDS = 45  # At most 30s for candidate execution, plus Docker startup.

# Bootstrap trusted repo modules from stdin; nothing from the host is mounted.
_WORKER = r"""
import ctypes
import json
import os
import resource
import signal
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace

# Keep the supervisor's Docker stdout inaccessible to the candidate process.
if ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0):  # PR_SET_DUMPABLE
    raise OSError(ctypes.get_errno(), 'cannot protect grader file descriptors')
signal.signal(signal.SIGINT, signal.SIG_IGN)

OUTPUT_LIMIT = 64 * 1024  # Per stream. Only the verdict reaches Docker stdout.


def limits():
    max_file = OUTPUT_LIMIT + 1
    resource.setrlimit(resource.RLIMIT_FSIZE, (max_file, max_file))
    memory = 128 * 1024**2
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))


def bounded_run(args, *, capture_output, encoding, errors, **kwargs):
    # Regular files make RLIMIT_FSIZE effective and let timeouts finish even if
    # a candidate subprocess inherits stdout. PID 1 exit ends the container.
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        result = subprocess.run(
            args, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
            preexec_fn=limits, **kwargs,
        )
        if result.returncode:
            return result
        if any(os.fstat(stream.fileno()).st_size > OUTPUT_LIMIT for stream in (stdout, stderr)):
            return subprocess.CompletedProcess(args, 1, '', 'candidate output limit exceeded')
        stdout.seek(0)
        result.stdout = stdout.read(OUTPUT_LIMIT).decode(encoding, errors)
        return result


payload = json.load(sys.stdin)
package = sys.modules['pipeline'] = ModuleType('pipeline')
package.__path__ = []
for name, source in payload['modules'].items():
    qualified = f'pipeline.{name}'
    module = sys.modules[qualified] = ModuleType(qualified)
    module.__package__ = 'pipeline'
    exec(compile(source, qualified, 'exec'), vars(module))

from pipeline.execution import evaluate_candidate
from pipeline.schema import Task

# Substitute bounded capture only in execution.py; keep its grading semantics.
sys.modules['pipeline.execution'].subprocess = SimpleNamespace(
    run=bounded_run, TimeoutExpired=subprocess.TimeoutExpired,
)
task = Task.from_dict(payload['task'])
try:
    result = evaluate_candidate(task, payload['answer'])
except (RecursionError, UnicodeError):
    print('fail', flush=True)
else:
    print('pass' if result.full_tests_ok else 'fail', flush=True)
"""


@cache
def _sources() -> dict[str, str]:
    return {
        name: Path(__file__).with_name(f"{name}.py").read_text(encoding="utf-8")
        for name in ("schema", "prompts", "execution")
    }


def _remove_container(name: str) -> str:
    # Killing the Docker client alone does not stop a running container.
    try:
        result = subprocess.run(
            ["docker", "rm", "--force", name], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"; container cleanup failed: {exc}"
    if result.returncode and "No such container" not in result.stderr:
        return f"; container cleanup failed: {result.stderr.strip()[-500:]}"
    return ""


def grade(task: Task, answer: str) -> bool:
    """Check full tests; return False for rejected answers, raise for infrastructure failures."""
    if not answer or answer.isspace():
        return False

    name = f"week11-grade-{uuid4().hex}"
    command = [
        "docker", "run", "--rm", "--interactive", "--name", name,
        "--pull=never", "--platform=linux/amd64", "--network=none", "--ipc=none",
        "--user=65534:65534", "--read-only", "--workdir=/tmp",
        "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=16m,mode=1777",
        "--cap-drop=ALL", "--security-opt=no-new-privileges=true",
        "--cpus=1", "--memory=192m", "--memory-swap=192m", "--pids-limit=32",
        "--log-driver=none", "--entrypoint=python", _IMAGE, "-I", "-B", "-c", _WORKER,
    ]
    metadata = {
        "candidate_as_text": bool(task.metadata.get("candidate_as_text")),
        "module_compile": bool(task.metadata.get("module_compile")),
        "min_timeout_seconds": min(30, float(task.metadata.get("min_timeout_seconds") or 0)),
    }
    try:
        payload = json.dumps({
            "modules": _sources(), "answer": answer,
            "task": {
                "task_id": task.task_id, "dataset": task.dataset,
                "task_type": task.task_type, "prompt": "", "metadata": metadata,
                "sample_tests": task.sample_tests, "tests": task.tests,
            },
        }, separators=(",", ":")).encode("ascii")
        result = subprocess.run(command, input=payload, capture_output=True,
                                timeout=_DOCKER_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        cleanup = _remove_container(name)
        raise GradingInfrastructureError(f"Docker grader timed out{cleanup}") from exc
    except KeyboardInterrupt:
        _remove_container(name)
        raise
    except OSError as exc:
        raise GradingInfrastructureError(f"Cannot start Docker grader: {exc}") from exc

    if result.returncode == 0 and result.stdout in (b"pass\n", b"fail\n"):
        return result.stdout == b"pass\n"
    detail = result.stderr[-500:].decode("utf-8", errors="replace").strip()
    raise GradingInfrastructureError(
        f"Docker grader did not return a verdict (exit {result.returncode})"
        + (f": {detail}" if detail else "")
    )


if __name__ == "__main__":
    smoke = Task(
        task_id="smoke/add", dataset="smoke", task_type="algorithm", prompt="Add a and b.",
        tests=["scope = {}\nexec(CANDIDATE, scope)\nassert scope['add'](2, 3) == 5"],
        metadata={"candidate_as_text": True, "module_compile": True},
    )
    assert grade(smoke, "```python\ndef add(a, b):\n    return a + b\n```")
    assert not grade(smoke, "def add(a, b):\n    return a * b")
    assert not grade(smoke, "print('x' * 70000)\ndef add(a, b):\n    return a + b")
    assert not grade(smoke, " \n")
    print("Week 11 grader smoke passed")
