import pytest
from pydantic_monty import Monty

from pipeline.week15_fresh import Task, _draft, grade


@pytest.fixture(scope='module')
def pool():
    with Monty(max_processes=1) as sandbox:
        yield sandbox


def test_hidden_checks_hit_boundaries_without_changing_draft_validity(pool):
    task = Task('threshold', 'def inside(x):', 'Return whether x is between 0 and 9 inclusive.',
                (((0,), True), ((8,), True), ((9,), True), ((10,), False), ((-1,), False)))
    raw = '```python\ndef inside(x):\n    return 0 <= x < 9\n```'
    draft = _draft(dict(raw=raw, finish_reason='stop', usage=dict(prompt_tokens=18, completion_tokens=15)))
    assert draft.valid and draft.compile_ok
    assert not grade(pool, task, draft.code)
    assert grade(pool, task, 'def inside(x): return 0 <= x <= 9')
    assert not grade(pool, task, 'def inside(x): return int(0 <= x <= 9)')


def test_grader_compares_nested_return_types(pool):
    task = Task('nested', 'def pair(xs):', 'Repeat xs as a pair of lists.',
                ((([],), ([], [])), (([1, 2],), ([1, 2], [1, 2]))))
    assert grade(pool, task, 'def pair(xs): return (xs, xs)')
    assert not grade(pool, task, 'def pair(xs): return [xs, xs]')
    assert not grade(pool, task, 'def pair(xs): return ([bool(x) for x in xs], xs)')


@pytest.mark.parametrize('code', [
    'return 4',
    'def other(x): return x',
    'def ident(x): return x\nassert False',
    'def ident(x):\n    import math\n    return x',
    'def ident(x):\n    global repr\n    repr = str\n    return x',
    'def ident(x):\n    while True:\n        x += 1',
    'def ident(x): return ident(x)',
    'def ident(x): return 10 // 0',
])
def test_invalid_and_unbounded_submissions_fail_without_poisoning_pool(pool, code):
    task = Task('identity', 'def ident(x):', 'Return x.', (((4,), 4),))
    assert not grade(pool, task, code)
    assert grade(pool, task, 'def ident(x): return x')
