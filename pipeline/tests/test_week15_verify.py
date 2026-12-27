import pytest

from pipeline import week15_verify as verify
from pipeline.week12_policy import Draft, Request


def draft(code, *, truncated=False):
    return Draft(code, True, True, truncated, 0, 0, 0)


def inverse(body, output, arity=1, params='x', instruction='Do not repeat or rewrite f.'):
    shape = "the argument's value" if arity == 1 else f'a tuple of the {arity} positional arguments'
    prompt = (f'Find arguments for which the function below returns {output}. '
              f'f takes {arity} argument(s) in this call. {instruction} '
              f'Answer with a single line `ARGS = <value>`, where <value> is {shape}, '
              f'written as a Python literal.\n\n```python\ndef f({params}):\n    {body}\n```')
    return Request.parse(prompt, False)


def forward(body):
    return Request.parse(
        'Predict the exact value returned by f(1) for the function below, by reasoning about the code. '
        'Do not repeat, call or rewrite f. Answer with a single line `ANSWER = <value>`, '
        f'where <value> is a Python literal.\n\n```python\ndef f(x):\n    {body}\n```', False)


def test_inverse_verifies_the_proposal_without_searching():
    req = inverse('return x[::-1]', "'cat. f takes 2 arguments. Do not call f'")
    assert verify.flags(req, draft("ARGS = 'f llac ton oD .stnemugra 2 sekat f .tac'")) == ()
    assert verify.flags(req, draft("ARGS = 'cat. f takes 2 arguments. Do not call f'")) == ('inverse_output_mismatch',)
    req = inverse('return x + y', '4', arity=2, params='x, y')
    assert verify.flags(req, draft('ARGS = 1, 3')) == ()
    assert verify.flags(req, draft('ARGS = (1, 2)')) == ('inverse_output_mismatch',)
    assert verify.flags(req, draft('ARGS = [1, 3]')) == ('inverse_arity_mismatch',)
    assert verify.flags(req, draft('ARGS = (4,)')) == ('inverse_arity_mismatch',)


def test_inverse_does_not_unpack_single_tuple_and_handles_zero_args():
    req = inverse('return x[0]', '4')
    assert verify.flags(req, draft('ARGS = (4,)')) == ()
    assert verify.flags(req, draft('ARGS = (9,)')) == ('inverse_output_mismatch',)
    assert verify.flags(req, draft('ARGS = ()')) == ('inverse_domain_error',)
    req = inverse('return 4', '4', arity=0, params='')
    assert verify.flags(req, draft('ARGS = ()')) == ()
    assert verify.flags(req, draft('ARGS = (4,)')) == ('inverse_arity_mismatch',)


def test_inverse_handles_mutation_and_abstains_on_unsupported_or_limited_runs():
    req = inverse('x.append(4)\n    return x', '[4]')
    assert verify.flags(req, draft('ARGS = []')) == ()
    assert verify.flags(req, draft('ARGS = [1]')) == ('inverse_output_mismatch',)
    unsupported = inverse('return x.not_a_method()', '4')
    assert verify.flags(unsupported, draft('ARGS = 4')) == ()
    infinite = inverse('while True:\n        pass', '4')
    assert verify.flags(infinite, draft('ARGS = ()')) == ()


def test_single_inverse_proposal_and_no_call_instruction_gate(monkeypatch):
    def unexpected_pool():
        pytest.fail('ineligible prompt or draft started Monty')

    monkeypatch.setattr(verify, '_monty_pool', unexpected_pool)
    req = inverse('return x', '678')
    assert verify.flags(req, draft('ARGS = 1\nARGS = 678')) == ()
    assert verify.flags(req, draft('ARGS = 678', truncated=True)) == ()
    assert verify.flags(req, draft('ARGS = int("678")')) == ()
    assert verify.flags(inverse('return x', '678', instruction='Do not repeat, call or rewrite f.'),
                        draft('ARGS = 678')) == ()


def test_neither_public_nor_draft_source_has_host_effects(tmp_path, monkeypatch):
    marker = tmp_path / 'host-write'
    payload = f'open({str(marker)!r}, "w").write("bad")'
    req = inverse(f'{payload}\n    return x', '7878')
    assert verify.flags(req, draft('ARGS = 7878')) == ()
    assert not marker.exists()

    def unexpected_pool():
        pytest.fail('draft source was not a single proposed literal')

    monkeypatch.setattr(verify, '_monty_pool', unexpected_pool)
    req = inverse('return x', '7878')
    assert verify.flags(req, draft(f'ARGS = {payload}')) == ()
    assert verify.flags(req, draft(f'{payload}\nARGS = 7878')) == ()
    assert not marker.exists()


def test_forward_structural_and_type_checks_never_start_monty(monkeypatch):
    monkeypatch.setattr(verify, '_monty_pool', lambda: pytest.fail('forward prompt started Monty'))
    req = forward('if x:\n        return [i for i in range(x)]\n    return [1]')
    assert verify.flags(req, draft('ANSWER = (1,)')) == ('forward_type_mismatch',)
    assert verify.flags(req, draft('ANSWER = f(1)')) == ('forward_nonliteral_answer',)
    assert verify.flags(req, draft('WRONG = [1]')) == ('forward_nonliteral_answer',)
    assert verify.flags(req, draft('ANSWER = [99]')) == ()  # Shape/type, not answer computation.
    assert verify.flags(forward('return 1'), draft('ANSWER = True')) == ()
    assert verify.flags(forward('if x:\n        return []'), draft('ANSWER = None')) == ()
    assert verify.flags(forward('return x.unknown()'), draft('ANSWER = None')) == ()
    assert verify.flags(forward('return -1'), draft('ANSWER = "-1"')) == ('forward_type_mismatch',)
    assert verify.flags(forward('return (x, x + 1)'), draft('ANSWER = (1,)')) == ('forward_length_mismatch',)
    assert verify.flags(forward('return [*x]'), draft('ANSWER = []')) == ()
    assert verify.flags(forward('return (x, x + 1)'), draft('ANSWER = (9, 9)')) == ()


def test_function_interface_checks_calls_without_invoking_candidate():
    prompt = 'Implement the function below.\n\ndef lookup(rows, /, limit: int = 2, *, strict: bool):'
    req = Request.parse(prompt, True)
    assert verify.flags(req, draft('def lookup(data, *args, **kwargs): return data')) == ()
    assert verify.flags(req, draft('def lookup(data, *, strict): return data')) == ('function_signature_mismatch',)
    assert verify.flags(req, draft('def lookup(data, limit, *, strict): return data')) == ('function_signature_mismatch',)
    assert verify.flags(req, draft('def lookup(data, limit=2, *, strict): return data')) == ()
    assert verify.flags(req, draft('def helper(data): return data')) == ('function_missing_entrypoint',)
    assert verify.flags(req, draft('from elsewhere import lookup')) == ()
    assert verify.flags(req, draft('def helper(x): return x\nlookup = helper')) == ()
    assert verify.flags(req, draft('def lookup(x): return x\nif flag:\n    lookup = other')) == ()
    assert verify.flags(req, draft('@wrapper\ndef lookup(x): return x')) == ()
    optional = Request.parse('Implement the function below.\n\ndef lookup(x, *, strict=False):', False)
    assert verify.flags(optional, draft('def lookup(x): return x')) == ('function_signature_mismatch',)
    keyword = Request.parse('Implement the function below.\n\ndef lookup(*, strict):', True)
    assert verify.flags(keyword, draft('def lookup(strict=False, /, **opts): return opts')) == ()
    assert verify.flags(keyword, draft('def lookup(strict, /, **opts): return opts')) == ('function_signature_mismatch',)


def test_fragment_checks_outer_return_and_explicit_literal_length():
    body = Request.parse('```python\ndef f(rows):\n```\n' + verify._BODY, False)
    inner = 'def helper():\n    return []'
    assert verify.flags(body, draft(inner)) == ('fragment_missing_return',)
    assert verify.flags(body, draft(inner + '\nreturn helper()')) == ()

    prompt = ('Problem:\nThe result length must be 3.\nA:\n```python\nxs = load_data()\n```\n'
              'result = ... # put solution in this variable')
    req = Request.parse(prompt, False)
    assert verify.flags(req, draft('result = [1, 2]')) == ('fragment_length_mismatch',)
    assert verify.flags(req, draft('result = [*xs]')) == ()
    assert verify.flags(req, draft('set = lambda: [1, 2, 3]\nresult = set()')) == ()
    assert verify.flags(req, draft('result: result.extend([2, 3]) = [1]')) == ()
    assert verify.flags(req, draft('result = {1, True, 2}')) == ('fragment_length_mismatch',)
    assert verify.flags(req, draft('result = [1, 2, 3]')) == ()
    assert verify.flags(req, draft('result = [1, 2]\nresult.append(3)')) == ()
    example = Request.parse(prompt.replace('The result length must be 3.', 'Example: result length is 3.'), False)
    assert verify.flags(example, draft('result = [1, 2]')) == ()
    fenced = Request.parse(prompt.replace('The result length must be 3.', '```python\n'
                                         'The result length must be 3.\n```'), False)
    assert verify.flags(fenced, draft('result = [1, 2]')) == ()
