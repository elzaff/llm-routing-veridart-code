import pytest

from pipeline.week12_policy import Draft
from pipeline.week13_recovery import Candidates, Public


def draft(valid):
    return Draft('def f(x): return x', valid, True, False, 30, 10, 0)


def test_specialist_does_not_observe_or_purchase_old_second(monkeypatch):
    public = Public('Fix f', 'f', ('def check(f):\n    assert f(2) == 3\ncheck(f)',))
    code = 'def f(x): return x + 1'
    cache = {'rows': [{'request_sha256': public.digest, 'raw': code}]}
    candidates = Candidates(None, None, cache)
    monkeypatch.setattr(candidates, 'validate', lambda req, candidate: 'pass' if candidate == code else 'failed')
    def forbidden():
        pytest.fail('Read an unpurchased answer')
    result = candidates.choose('specialist', public, draft(False), forbidden)
    assert result.external and result.calls == 2 and result.code == code
    assert candidates.choose('specialist', public, draft(True), forbidden) is None
    changed = Public('Fix f', 'f', ('def check(f):\n    assert f(2) == 4\ncheck(f)',))
    with pytest.raises(KeyError):
        candidates.choose('specialist', changed, draft(False), forbidden)


def test_local_timing_retains_public_pass_and_bills_second(monkeypatch):
    public = Public('Double the input.', 'f', ('assert f(1) == 2',))
    candidates = Candidates(None, None, {'rows': []})
    monkeypatch.setattr(candidates, 'propose', lambda req: 'def f(x): return 2*x')
    failed = draft(False)
    assert candidates.choose('local_after', public, failed, lambda: draft(True)) is None
    assert candidates.choose('local_after', public, failed, lambda: failed).calls == 2
    assert candidates.choose('local_first', public, failed, lambda: pytest.fail('Unpaid')).calls == 1
    assert candidates.choose('local_first', None, failed, lambda: failed) is None
