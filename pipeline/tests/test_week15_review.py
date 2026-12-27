from dataclasses import replace

import pytest

from pipeline.week12_policy import Draft, EXPERT, PLAIN, THINK, Request
from pipeline.week15 import OUT
from pipeline.week15_policy import Router
from pipeline.week15_review import review


def draft(code):
    return Draft(code, True, True, False, 50, 10, 0)


@pytest.mark.parametrize('description,risky,alternative,choice', [
    ('Return coordinates of the first maximum', 'np.argmax(z.ravel())',
     'np.unravel_index(np.argmax(z), z.shape)', PLAIN),
    ('Return fitted coefficients', 'optimize.least_squares(f, v)',
     'optimize.least_squares(f, v).x', PLAIN),
    ('Hide marks', 'axis.tick_params(width=0)', 'axis.tick_params(left=False)', PLAIN),
    ('Pick a maximum per group', "x[x.a == x.groupby('b').a.transform('max')]",
     "x.loc[x.groupby('b').a.idxmax()]", PLAIN),
    ('Average columns', 'frame.apply(lambda s: frame[s].mean())', 'frame.apply(lambda s: s.mean())', THINK),
    ('Create fixed width blocks', 'np.array_split(a, n // k)', 'np.array_split(a[:k*m], m)', THINK),
    ('Encode labels', 'tf.one_hot(tags, 6, tf.float32)', 'tf.one_hot(tags, 6, dtype=tf.float32)', THINK),
    ('Normalize rows', 'y / np.linalg.norm(y)', 'y / (np.linalg.norm(y) + eps)', THINK),
])
def test_review_flags_risk_not_alternative(description, risky, alternative, choice):
    req = Request.parse(description + '\n# SOLUTION START', False)
    assert review(req, draft(risky), req.kind)[1] == choice
    assert not review(req, draft(alternative), req.kind)


def test_do_not_infer_shape_or_tie_policy_unconditionally():
    optimized = draft('rec = opt.minimize(fun, x)\nparams = rec.x')
    assert not review(Request.parse('Find parameters', False), optimized, 'fragment')
    guarded = draft('if np.linalg.norm(x) > 0:\n    y = x / np.linalg.norm(x)')
    assert not review(Request.parse('Normalize', False), guarded, 'fragment')
    assert not review(Request.parse('Flat index', False), draft('idx = np.argmax(x)'), 'fragment')
    assert not review(Request.parse('Keep all ties', False),
                      draft("out = d[d.x == d.groupby('a').x.transform('max')]"), 'fragment')


def test_conservative_review_respects_allowlist_and_abstains_on_double_warning():
    router = replace(Router.load(OUT / 'router.json'), contract_review=True)
    req = Request.parse('Normalize rows.\n# SOLUTION START', False)
    risky = draft('z = x / np.sqrt(v)')
    clean = draft('z = x / (np.sqrt(v) + eps)')
    choice = router.route(req, {EXPERT: risky, THINK: clean}.__getitem__)
    assert choice.second == choice.returned == THINK
    tied = router.route(req, {EXPERT: risky, THINK: risky}.__getitem__)
    assert tied.returned == EXPERT and tied.second == THINK
    restricted = router.route(req, {EXPERT: risky, PLAIN: clean}.__getitem__, allowed=(EXPERT, PLAIN))
    assert restricted.returned == PLAIN
    pinned = router.route(req, {EXPERT: risky}.__getitem__, allowed=(EXPERT,))
    assert pinned.returned == EXPERT and not pinned.second


def test_failed_public_check_can_trigger_diverse_retry_but_never_override_a_pin():
    router = replace(Router.load(OUT / 'router.json'), contract_review=True)
    req = Request.parse('Sort a list.\ndef sort_it(items):', True)
    bad = replace(draft('def sort_it(items): return items'), valid=False)
    good = draft('def sort_it(items): return sorted(items)')
    choices = {'qwen3-4b': bad, 'qwen3-1.7b': good}
    assert router.route(req, choices.__getitem__).returned == 'qwen3-1.7b'
    assert router.route(req, {**choices, EXPERT: good}.__getitem__, force_fallback=EXPERT).returned == EXPERT
    assert not router.route(req, {'qwen3-4b': good}.__getitem__).second


def test_public_success_outweighs_a_heuristic_warning_but_two_failures_keep_first(monkeypatch):
    from pipeline import week15_policy

    router = replace(Router.load(OUT / 'router.json'), contract_review=True)
    req = Request.parse('Compute a sum of a list.\ndef total(values):', True)
    wrong = replace(draft('def total(values): return 0'), valid=False)
    passed = draft('def total(values): return sum(values)')
    monkeypatch.setattr(week15_policy, 'issues', lambda r, d, v: ('metamorphic_violation',) if d.valid else ('failed',))
    choices = {'qwen3-4b': wrong, 'qwen3-1.7b': passed}
    assert router.route(req, choices.__getitem__).returned == 'qwen3-1.7b'
    choices['qwen3-1.7b'] = wrong
    assert router.route(req, choices.__getitem__).returned == 'qwen3-4b'
