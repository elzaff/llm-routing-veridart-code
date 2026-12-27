import pytest
from pydantic_monty import Monty

from pipeline.week12_policy import Draft
from pipeline.week13_local import LocalRouter, MixedRouter, _agree, _probes
from pipeline.week13_recovery import Public, Recovery
from pipeline.week13_wasi import BINARY, Sandbox


@pytest.fixture(scope='module')
def sandbox():
    if not BINARY.exists():
        pytest.skip('Install pinned WASI interpreter with pipeline.week13_local')
    return Sandbox()


@pytest.fixture(scope='module')
def router(sandbox):
    with Monty(max_processes=1) as pool:
        yield LocalRouter(pool, sandbox)


def draft(code, valid=False):
    return Draft(code, valid, True, False, 12, 22, 0)


def forbidden():
    pytest.fail('Unpurchased second draft observed')


def test_repair_uses_purchased_expression_and_generalizes(router, sandbox):
    public = Public('Compute the adjusted total.\ndef adjust(x, y):', 'adjust', (
        'assert adjust(2, 3) == 11', 'assert adjust(4, 5) == 25', 'assert adjust(7, 3) == 26'))
    bad = draft('def adjust(x, y): return 5 + x / y')
    result = router.choose('agreement', public, draft(''), lambda: bad)
    assert result and result.action == 'second_patch' and result.calls == 2 and not result.external
    assert sandbox.score(result.code, 'adjust', 'assert adjust(-4, 2) == -3') == 'pass'
    assert router.choose('agreement', public, draft(''), lambda: draft('def adjust(x, y): return 5+x*y', True)) is None
    assert router.choose('agreement', public, draft('', True), forbidden) is None


def test_underdetermined_and_constant_output_repairs_abstain(router):
    # Both x / y and x // y pass these examples; not interchangeable on unseen inputs.
    public = Public('Compute a score.', 'f', ('assert f(6, 3) == 2', 'assert f(12, 4) == 3', 'assert f(8, 2) == 4'))
    assert router.patch(public, draft('def f(x, y): return x + y')) is None
    flat = Public('Compute a score.', 'f', ('assert f(1) == 0', 'assert f(3) == 0', 'assert f(4) == 0'))
    assert router.patch(flat, draft('def f(x): return x + x')) is None


def test_neighbor_probe_rejects_public_only_agreement(router, sandbox, monkeypatch):
    public = Public('Repair f', 'f', ('def check(f):\n    assert f(2) == 4\n    assert f(4) == 8\ncheck(f)',))
    a = 'def f(x): return x * 2'
    b = 'def f(x): return x * 2 + x % 2'
    assert set(_probes(public)).isdisjoint({'(2,)', '(4,)'})
    assert not _agree(sandbox, public, a, b)
    monkeypatch.setattr(router, 'propose', lambda p: a)
    monkeypatch.setattr(router, 'patch', lambda p, d: b)
    assert router.choose('two_pass', public, draft(''), forbidden).calls == 1
    assert router.choose('agreement', public, draft(''), lambda: draft(a, True)) is None
    monkeypatch.setattr(router, 'patch', lambda p, d: 'def f(x): return x + x')
    result = router.choose('agreement', public, draft(''), forbidden)
    assert result.calls == 1 and result.action == 'agreement'


def test_selective_specialist_never_reads_an_unpaid_answer(router, monkeypatch):
    public = Public('Fix f', 'f', ('def check(f):\n    assert f(3) == 6\ncheck(f)',))
    early = Recovery('agreement', 'def f(x): return x + x', 1)
    monkeypatch.setattr(router, 'early', lambda *_: early)
    cold = MixedRouter(router, {'rows': []})
    assert cold.choose('specialist_selective', public, draft(''), forbidden) == early
    monkeypatch.setattr(router, 'early', lambda *_: None)
    expert = 'def f(x): return 2*x'
    mixed = MixedRouter(router, {'rows': [{'request_sha256': public.digest, 'raw': expert}]})
    assert mixed.choose('specialist_selective', public, draft(''), forbidden) == Recovery(
        'specialist', expert, 2, True)


def test_probe_isolates_argument_mutation_and_declines_insufficient_evidence(sandbox):
    public = Public('List', 'f', ('assert f([1,2,3]) == [1,2,3,1]',))
    assert _agree(sandbox, public, 'def f(xs):\n    xs.append(1)\n    return xs', 'def f(xs): return xs + [1]')
    empty = Public('Scalar', 'f', ('assert f(2) == 4',))
    assert not _agree(sandbox, empty, 'def f(x): return 2*x', 'def f(x): return x+x')
