import pytest

from pipeline.week13_wasi import BINARY, Sandbox, exact_checks


@pytest.fixture(scope='module')
def runtime():
    if not BINARY.exists():
        pytest.skip('Run pipeline.week13_recovery first to install the pinned WASI interpreter')
    return Sandbox()


def test_guest_checks_failure_isolation_and_resource_cap(runtime):
    checks = 'assert f() == 7'
    assert runtime.score('def f(): return 7', 'f', checks) == 'pass'
    assert runtime.score('def f(): return 8', 'f', checks) == 'failed'
    assert runtime.score('def f(): return open("README.md").read()', 'f', checks) == 'failed'
    assert runtime.score('def f():\n    while True: pass', 'f', checks) == 'trap'
    assert runtime.score('raise SystemExit(0)', 'f', checks) != 'pass'
    assert runtime.score('def f(): return 1', 'f', 'assert f() == 1') == 'pass'


def test_exact_grader_rejects_non_literal_or_relaxed_contracts():
    loop = 'for i, (inp, exp) in enumerate(zip(inputs, results)):\n    assertion(f(*inp), exp, 0)'
    literal = 'inputs = [[4], [5]]\nresults = [8, 10]\n' + loop
    checks = exact_checks(literal, 'f')
    assert '[8, 10]' in checks and 'strict=True' in checks
    for corrupt in (literal.replace('exp, 0', 'exp, 0.01'), literal.replace('10]', '10.0]'),
                    literal.replace('8, 10', '8'), literal.replace('8, 10', 'f(4), f(5)')):
        with pytest.raises(ValueError):
            exact_checks(corrupt, 'f')
