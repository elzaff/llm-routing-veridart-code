import ast

from pipeline.week12_contract import route_hybrid, route_models
from pipeline.week12_literal import solve_literal
from pipeline.week12_policy import EXPERT, ORIGINAL, PLAIN, THINK, Draft, Request


def _forward(source, args="'xyz'"):
    return (f'Predict the exact value returned by f({args}) for the function below. '
            f'Answer `ANSWER = <value>`.\n\n```python\n{source}\n```')


def _draft(code, valid=True):
    return Draft(code, valid, valid, False, 15, 30, 0)


def test_literal_output_without_llm_or_execution():
    prompt = _forward("def f(text):\n    words = text.split('/')\n    return '-'.join(words).upper()", "'a/b'")
    assert route_hybrid(Request.parse(prompt, False), {}.__getitem__) == "ANSWER = 'A-B'"
    assert solve_literal(_forward('def f(x):\n    return x.replace("a", "z")', "'a\\nb'")) == "ANSWER = 'z\\nb'"


def test_inverse_witness_and_unreachable_output():
    prompt = ("Find arguments for which the function below returns 'AB'. f takes 2 argument(s). "
              "`ARGS = <value>`\n```python\ndef f(x,y):\n    return (x+y).upper()\n```")
    answer = solve_literal(prompt)
    x, y = ast.literal_eval(answer.split(' = ')[1])
    assert (x + y).upper() == 'AB'
    assert solve_literal(prompt.replace('(x+y).upper()', "'Z'")) is None


def test_unsupported_programs_never_call_host_or_loop_forever():
    for body in ("return open('secret')", 'return x.__class__', 'while True:\n        x = x',
                 'return x * 10000000', 'return f(x)', 'return x[100]', 'import os\n    return 1'):
        prompt = _forward('def f(x):\n    ' + body)
        assert solve_literal(prompt) is None
        paid = {THINK: _draft('', False), EXPERT: _draft('ANSWER = 42')}
        assert route_hybrid(Request.parse(prompt, False), paid.pop) == EXPERT
        assert not paid


def test_fragment_in_place_update_and_missing_output():
    req = Request.parse('table = ... # put solution in this variable', False)
    first = _draft("table.loc[0, 'c'] = 3")
    assert route_models(req, {EXPERT: first}.__getitem__) == EXPERT
    paid = {EXPERT: _draft('df = df.copy()'), PLAIN: _draft('table = df.copy()')}
    assert route_models(req, paid.pop) == PLAIN and not paid
    assert route_models(req, {EXPERT: _draft('x = 2'), PLAIN: _draft('y = 1')}.__getitem__) == EXPERT


def test_repair_requires_passed_public_check():
    req = Request.parse('The function `f` has a bug. Return the corrected function.', True)
    paid = {ORIGINAL: _draft('def f(): return 0', False), EXPERT: _draft('def f(): return 1')}
    assert route_hybrid(req, paid.pop) == EXPERT and not paid
