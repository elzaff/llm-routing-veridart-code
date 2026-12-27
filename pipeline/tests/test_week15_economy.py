from fastapi.testclient import TestClient
import pytest

from pipeline.week12_policy import Draft, EXPERT, FAST, PLAIN, THINK, Request
from pipeline.week15_economy import Economy
from pipeline.week15_reviewed import Reviewed
from pipeline.week15_economy_replay import measure, summarize
from pipeline.week15_service import Completion, ServingConfig, create_app


def draft(code, *, valid=True, cut=False):
    return Draft(code, valid, True, cut, 10, 20, 0)


def test_passing_function_does_not_buy_an_expert_and_restrictions_are_honored():
    req = Request.parse('def twice(x):', True)
    ok = draft('def twice(x): return x * 2')
    assert Economy().route(req, {FAST:ok}.__getitem__).returned == FAST
    assert Economy().route(req, {EXPERT:ok}.__getitem__, allowed=(EXPERT,)).returned == EXPERT
    with pytest.raises(ValueError):
        Economy().route(req, {}.__getitem__, allowed=())
    assert Economy().route(Request.parse(req.prompt,False), {EXPERT:ok}.__getitem__).returned == EXPERT


def test_reformatted_bug_escalates_despite_one_passing_example():
    req = Request.parse('The function below has a bug.\n```python\ndef tokens(x): return x//2+1\n```',True)
    options = {FAST:draft('def tokens(x):\n    return x // 2 + 1'),EXPERT:draft('def tokens(x): return (x+1)//2')}
    decision = Economy().route(req, options.__getitem__)
    assert decision.returned == EXPERT and decision.reason=='unchanged_patch'
    options[EXPERT] = draft('def tokens(x): return 1',valid=False)
    assert Economy().route(req,options.__getitem__).returned == FAST


def test_both_purchases_charged_and_hidden_verdict_read_only_after_commit():
    events = []
    def read(m, public):
        events.append((m,public))
        if public:
            return draft('print(4)', valid=m!=FAST,cut=m==FAST)
        return (int(m==PLAIN), 40, {FAST:1., PLAIN:2., EXPERT:6.}[m])
    r = measure(Request.parse('Read stdin.',True), read,task='a',group='a',kind='algorithm')
    assert events[:2]==[(FAST,True),(PLAIN,True)] and all(not public for _,public in events[2:])
    assert r['returned']==PLAIN and r['cost']==3 and r['tokens']==80 and r['expert_cost']==6
    summary = summarize([r,dict(r,group='b',cost=9.,expert_cost=10.,passed=0)],'active_seconds')
    assert summary['saved_pct']==25 and summary['calls']==4 and not summary['meets_point_target']


def test_chat_requires_positive_example_evidence_and_returns_verbatim_draft():
    config = ServingConfig.model_validate({'models':{m:{'serving_id':m,'base_url':'http://127.0.0.1:8080'}
                                                     for m in (EXPERT,FAST)}})
    prompt = 'def next_value(x):\nassert next_value(1) == 2'
    correct = '```python\ndef next_value(x): return x+1\n```'
    answers = {FAST:correct,EXPERT:correct}
    def generate(endpoint, request):
        return Completion(answers[endpoint.serving_id], 'stop', 5, 10)
    with TestClient(create_app(Economy(),config,generate=generate),base_url='http://127.0.0.1') as client:
        def send(text):
            return client.post('/v1/chat/completions', json={'model':'router','messages':[{'role':'user','content':text}]}).json()
        assert send(prompt)['model']==FAST
        answers[FAST]='def next_value(x): return x'
        r=send(prompt)
        assert r['model']==EXPERT and r['usage']['total_tokens']==30 and r['choices'][0]['message']['content']==correct
        answers[FAST]='import missing_dependency\ndef next_value(x): return x'
        assert send(prompt)['model']==EXPERT
        blocked=send('Do not execute any code.\n'+prompt)
        assert blocked['model']==EXPERT and blocked['router']['drafts_used']==1


@pytest.mark.parametrize(('spec','body','reason'),[
    ('Return sorted pairs.', 'return list(x.items())', 'ordering_not_explicit'),
    ('Round halves away from zero.', 'return round(x)', 'rounding_convention'),
    ('Return names without duplicates.', 'return list(x)', 'uniqueness_obligation'),
    ('Check for cycles.', 'return x[0]', 'cycle_or_missing_link'),
    ('Return the signed residue modulo 17.', 'return x % 17', 'residue_domain'),
    ('Scan a half-open grid.', 'return [[0 for j in range(n+1)] for i in range(m+1)]', 'padded_bounds'),
])
def test_review_only_buys_second_draft_if_allowed_and_rejects_public_failures(spec,body,reason):
    req=Request.parse(f'{spec}\\ndef solve(x):', True)
    cheap=draft(f'def solve(x): {body}')
    pool={FAST:cheap,EXPERT:draft('def solve(x): return False',valid=False)}
    decision=Reviewed().route(req,pool.__getitem__)
    assert (decision.first,decision.second,decision.returned,decision.reason)==(FAST,EXPERT,FAST,reason)
    assert Reviewed().route(req,pool.__getitem__,allowed=(FAST,)).second==''


def test_review_accepts_explicit_sort_and_does_not_buy_a_third_call():
    req=Request.parse('Return sorted names.\\ndef names(x):', True)
    ok=draft('def names(x): return sorted(x)')
    assert Reviewed().route(req,{FAST:ok}.__getitem__).returned==FAST
    pool={FAST:draft('def names(x): return x'),EXPERT:ok}
    assert Reviewed().route(req,pool.__getitem__).returned==EXPERT
    pool[FAST]=draft('def names(x): return x',valid=False)
    assert Reviewed().route(req,pool.__getitem__).reason=='failed'


def test_forward_loop_is_inspected_without_calling_the_function():
    req=Request.parse('Predict the exact value returned by f(2). Do not call f. ANSWER = <value>\n'
                      '```python\ndef f(x):\n    for i in range(x): x += i\n    return x\n```',False)
    assert Economy().route(req,{THINK:draft('ANSWER = 3')}.__getitem__).returned==THINK
