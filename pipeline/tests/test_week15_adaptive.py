from dataclasses import replace

import pytest

from pipeline.week12_data import Case, TINY
from pipeline.week12_policy import Draft, EXPERT, FAST, ORIGINAL, THINK, Request
from pipeline.week15_adaptive import Adaptive, Budget
from pipeline.week15_adaptive_replay import _comparison, play


def draft(code='def order(xs): return sorted(xs)', *, valid=True, tokens=25):
    return Draft(code, valid, True, False, 20, tokens, 0)


def example():
    req = Request.parse('Return the sorted values.\ndef order(xs):', True)
    return Case('trial', 'source', 0, 0, 'function_writing', 'public_tests', req,
                {FAST:draft('def order(xs): return xs'), EXPERT:draft(tokens=100)},
                {FAST:0, EXPERT:1}, {}, {FAST:0.2, EXPERT:1.5})


@pytest.mark.parametrize('limit,passed,tokens', [(99,0,124), (100,0,125), (101,1,125)])
def test_shortened_trace_never_gets_the_future_answer_or_free_work(limit,passed,tokens):
    case = example()
    row = play(case,(FAST,EXPERT),Adaptive(),Budget(limit,200))
    assert row['passed']==passed and row['tokens']==tokens
    assert row['interrupted']==(not passed)
    assert row['returned']==(EXPERT if passed else FAST)
    assert row['second']==EXPERT
    assert play(case,(FAST,EXPERT),Adaptive())['cost']==pytest.approx(1.7)


def test_public_failure_gets_larger_rescue_budget_and_is_not_an_advisory():
    case = example()
    case.drafts[FAST] = replace(case.drafts[FAST],valid=False)
    calls = []
    def buy(mode,limit):
        calls.append((mode,limit))
        return case.drafts[mode]
    choice = Adaptive().route_budgeted(case.request,buy,Budget(50,150),allowed=(FAST,EXPERT))
    assert calls==[(FAST,None),(EXPERT,150)] and choice.returned==EXPERT
    with pytest.raises(ValueError,match='exceeded'):
        Adaptive().route_budgeted(case.request,buy,Budget(50,90),allowed=(FAST,EXPERT))
    with pytest.raises(ValueError,match='positive'):
        Budget(0,100)


def test_sparse_replay_does_not_impute_an_unobserved_challenger():
    case = example()
    del case.drafts[EXPERT]
    with pytest.raises(ValueError,match='Missing purchase'):
        play(case,(FAST,EXPERT),Adaptive())
    assert Adaptive().route(case.request,case.drafts.__getitem__,allowed=(FAST,)).returned==FAST
    with pytest.raises(ValueError):
        Adaptive().route(case.request,case.drafts.__getitem__,allowed=())


def test_collection_rescue_preserves_sentinel_contract_and_model_restrictions():
    req = Request.parse('Count distinct items in a list.\ndef count(xs):',True)
    answers = {FAST:draft('def count(xs): return len(xs)',valid=False),
               TINY:draft('def count(xs): return len(set(xs))'),
               EXPERT:draft('def count(xs): return len(set(xs))')}
    router = Adaptive()
    assert router.route(req,answers.__getitem__).returned==TINY
    assert router.route(req,answers.__getitem__,allowed=(FAST,EXPERT)).returned==EXPERT
    assert router.route(Request.parse('Preserve None. '+req.prompt,True),answers.__getitem__).returned==EXPERT


def test_large_repeated_ranges_trigger_reasoning_but_truncation_uses_direct_decoder():
    code='n=int(input())\nfor i in range(n):\n    for j in range(n): print(i+j)'
    answers={FAST:draft(code),EXPERT:draft('print(1)'),ORIGINAL:draft('print(2)')}
    small = Request.parse('Read stdin. n <= 100',True)
    large = Request.parse(r'Read stdin. n \leq 10^{6}',True)
    assert Adaptive().route(small,answers.__getitem__).returned==FAST
    assert Adaptive().route(large,answers.__getitem__).returned==EXPERT
    answers[FAST]=replace(answers[FAST],truncated=True)
    assert Adaptive().route(large,answers.__getitem__).returned==ORIGINAL


def test_formatting_and_history_are_not_accepted_on_one_happy_path():
    req = Request.parse('Predict the exact value returned by f([1]). Do not call f. ANSWER = <value>\n'
                        '```python\ndef f(xs): return [f"{x:03d}" for x in xs]\n```',False)
    assert Adaptive().route(req,{EXPERT:draft("ANSWER = ['001']")}.__getitem__).returned==EXPERT
    req = Request.parse('Return names ordered by most recent update.\ndef order(xs):\nassert order([1]) == [1]',False)
    answers={FAST:draft('def order(xs): return xs'),EXPERT:draft('def order(xs): return xs[::-1]')}
    decision=Adaptive().route(req,answers.__getitem__)
    assert decision.returned==EXPERT and decision.reason=='order_depends_on_history'


def test_source_repeats_are_not_independent_wins():
    row=play(example(),(FAST,EXPERT),Adaptive())
    rows=[dict(row,repeat=i) for i in range(4)]
    baseline=[dict(r,passed=0) for r in rows]
    report=_comparison(rows,baseline,'active_seconds')
    assert report['wins']==4 and report['exact_group_p']==1 and report['worst_leave_group_out_net']==0
