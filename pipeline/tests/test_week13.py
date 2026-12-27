"""Edge cases for conditional replay, not score targets."""
from dataclasses import replace

import pytest

from pipeline.week12_data import Case
from pipeline.week12_policy import Draft, EXPERT, FAST, Request, THINK
from pipeline.week13 import gate_audit, replay
from pipeline.week13_policy import Choice, Router, fit


def draw(index, *, valid=False, expert=0, alternative=1):
    req = Request.parse('Write a function f(x).', True)
    good = Draft('def f(x): return x', True, True, False, 10, 9, 0)
    drafts = {FAST: replace(good, valid=valid), THINK: good, EXPERT: good}
    truth = {FAST: int(valid), THINK: alternative, EXPERT: expert}
    prices = {FAST: .0002, THINK: .0008, EXPERT: .002}
    return Case('t', 'g', 1, index, 'function_writing', 'docstring', req, drafts, truth, prices, prices)


def test_nonexpert_can_rescue_and_unpaid_labels_cannot_affect_inference(tmp_path):
    cases = [draw(i) for i in range(3)]
    router, _ = fit(cases, [EXPERT, THINK, FAST], check='off')
    router.save(tmp_path / 'rules.json')
    test = draw(1, expert=1, alternative=0)
    paid = {FAST: test.drafts[FAST], THINK: test.drafts[THINK]}
    selected = Router.load(tmp_path / 'rules.json').route(test.request, paid.pop)
    assert selected.returned == THINK and not paid
    accepted = draw(2, valid=True)
    assert router.route(test.request, {FAST: accepted.drafts[FAST]}.__getitem__).returned == FAST


def test_retry_cannot_erase_first_or_bill_same_sample():
    draws = [draw(0), draw(1), draw(2, valid=True)]
    draws[0].truth[FAST] = 1  # a conflict between sample and full tests
    draws[1].api[FAST] = .01
    policy = Router(EXPERT, {}, check='off', retry_only=True)
    kept = replay(draws[0], draws, policy, {})
    assert (kept['second_run'], kept['selected_run'], kept['passed'], kept['joint']) == (1, 0, 1, 0)
    assert kept['api'] == pytest.approx(.0102)
    switched = replay(draws[0], draws, policy, {}, shift=1)
    assert (switched['selected_run'], switched['joint'], switched['calls']) == (2, 1, 2)


def test_pairing_excludes_self_and_counts_harm_after_selection():
    cases = [draw(0), draw(1, valid=True), draw(2, alternative=0)]
    cases[0].truth[FAST] = 1
    _, stats = fit(cases, (THINK, FAST), check='off')
    by_model = {r['model']: r for r in stats}
    assert by_model[FAST]['fix'] == .25  # one of four eligible ordered retries
    assert by_model[THINK]['fix'] == pytest.approx(2 / 6)
    assert by_model[THINK]['harm'] == pytest.approx(1 / 6)
    assert by_model[THINK]['sd'] > 0
    for corrupt in ([cases[0], cases[0]], [cases[0], replace(cases[1], fold=4)]):
        with pytest.raises(ValueError, match='repeats'):
            fit(corrupt, (FAST, THINK))


def test_stop_when_no_alternative_justifies_restart():
    draws = [draw(i, alternative=0) for i in range(3)]
    for c in draws:
        c.drafts[FAST] = replace(c.drafts[FAST], truncated=True)
    router, _ = fit(draws, (THINK, EXPERT), check='off')
    result = replay(draws[0], draws, router, {})
    assert result['calls'] == 1 and result['api'] == .0002 and result['passed'] == 0


def test_guard_has_no_third_call_and_only_reopens_flagged_acceptances():
    req = Request.parse('result = ... # put solution in this variable', False)
    missing = Draft('x = 1', True, True, False, 2, 2, 0)
    correct = replace(missing, code='result = 1')
    router = Router(EXPERT, {})
    prior = Choice(FAST, THINK, False)
    paid = {FAST: missing, THINK: correct}
    assert router.guard(req, prior, paid.pop) == prior and not paid
    assert router.guard(req, Choice(FAST), {FAST: correct}.pop).returned == FAST
    fixed = router.guard(req, Choice(FAST), {FAST: missing, EXPERT: correct}.pop)
    assert fixed.returned == EXPERT and fixed.flags == ('missing_target',)
    assert router.guard(req, Choice(FAST), {FAST: missing, EXPERT: missing}.pop).returned == FAST


def test_within_task_gate_excludes_constant_labels_and_tool_only_answers():
    cases = [draw(0), draw(1, valid=True), replace(draw(0), task_id='constant'), draw(2)]
    rows = [dict(first=FAST, second=m) for m in (EXPERT, '', '')] + [dict(first='', second='')]
    result, = gate_audit(cases, rows, 'hybrid')
    assert (result['mixed_tasks'], result['within_task_auc'], result['pooled_auc']) == (1, 1, .75)


def test_tool_requires_matching_grade_and_buys_no_draft():
    prompt = ('Predict the exact value returned by f(3) for the function below. '
              'Answer `ANSWER = <value>`.\n\n```python\ndef f(x):\n    return x + 1\n```')
    c = replace(draw(0), request=Request.parse(prompt, False), drafts={})
    policy = Router(EXPERT, {})
    result = replay(c, [c], policy, {'t': {'answer': 'ANSWER = 4', 'passed': 1}})
    assert result['calls'] == 0 and result['api'] == 0 and result['passed'] == 1
    with pytest.raises(ValueError, match='grading'):
        replay(c, [c], policy, {'t': {'answer': 'ANSWER = 0', 'passed': 0}})
