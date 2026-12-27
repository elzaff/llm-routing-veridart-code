from dataclasses import replace
from hashlib import sha256

import pytest
from pydantic_monty import Monty

from pipeline.week12_policy import Draft
from pipeline.week14 import Result, _budget_result, _metrics
from pipeline.week14_policy import allocate, classify
from pipeline.week14_witness import MAX_PROBES, recover


@pytest.fixture(scope='module')
def pool():
    with Monty(max_processes=1) as worker:
        yield worker


def test_truncation_and_syntax_before_logic_with_budget():
    failed = Draft('', False, False, True, 11, 16384, 16000)
    checks = ('def _run_stdin(code, given): pass\n_check(CANDIDATE)',)
    cut = classify('prompt', failed, checks)
    syntax = classify('prompt', replace(failed, truncated=False), checks)
    wrong = replace(failed, truncated=False, compile_ok=True)
    logic = classify('prompt', wrong, checks)
    repair = classify('prompt', wrong, ('def check(foo): pass',))
    assert (cut.cause, syntax.cause, logic.cause) == ('truncated', 'syntax', 'public_failure')
    assert cut.prompt_hash == sha256(b'prompt').hexdigest()
    assert classify('prompt', replace(failed, valid=True), checks) is None
    assert classify('prompt', wrong, ()) is None
    failures = {0: repair, 1: logic, 2: syntax, 3: cut}
    assert not allocate(failures, 19)
    assert allocate(failures, 39) == {3}
    assert allocate(failures, 40) == {2, 3}
    assert len(allocate(failures, 40, ranked=False)) == 2
    with pytest.raises(ValueError):
        allocate({-1: repair}, 100)


def test_external_price_is_not_zero_and_checkpoint_joint_is_not_imputed():
    row = Result(1, 1, 2, 0.001, 'expert', 1)
    metrics = _metrics([row, Result(0, 0, 0, 0, 'tool')])
    assert metrics['total_model_usd_1k'] is None
    assert metrics['max_external_usd_per_call_at_5'] == pytest.approx(0.009)
    with pytest.raises(ValueError):
        _metrics([replace(row, calls=3)])
    checkpoint = _budget_result({'max_tokens': '24576', 'output_tokens': '100', 'full_tests_ok': 'True'}, 0.001, 200)
    assert checkpoint.qwen == pytest.approx(0.00125)
    assert checkpoint.calls == 2 and _metrics([checkpoint])['joint_passed'] is None


def _request(goal, n, fn):
    return f'Find arguments for which the function below returns {goal!r}. f takes {n} argument(s).\n```python\n{fn}\n```'


def test_corrects_literal_seed_without_using_answer_as_code(pool, tmp_path):
    request = _request(12, 2, 'def f(x, y): return x*y')
    answer, tries = recover(pool, request, 'ARGS = (3, 3)')
    assert answer == 'ARGS = (4, 3)' and 0 < tries <= MAX_PROBES
    marker = tmp_path / 'marker'
    payload = f'ARGS = open({str(marker)!r}, "w")'
    result, _ = recover(pool, _request('abc', 1, 'def f(s): return s[::-1]'), payload)
    assert result == "ARGS = 'cba'" and not marker.exists()


def test_mutating_function_preserves_witness_and_refuses_forbidden_contracts(pool):
    request = _request([1, 2], 1, 'def f(xs):\n    xs.reverse()\n    return xs')
    assert recover(pool, request, '')[0] == 'ARGS = [2, 1]'
    assert recover(pool, 'Predict the exact value returned by f()', '') == (None, 0)
    assert recover(pool, _request(3, 1, 'def f(x):\n    import os\n    return 3'), '') == (None, 0)
    assert recover(pool, _request(3, 1, 'def f(x):\n    while True: pass'), '')[0] is None
