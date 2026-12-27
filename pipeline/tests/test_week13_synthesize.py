import pytest
from pydantic_monty import Monty

from pipeline.week13_synthesize import synthesize


@pytest.fixture(scope='module')
def sandbox():
    with Monty(max_processes=1) as pool:
        with pool.checkout(limits={'max_memory': 2_000_000, 'max_recursion_depth': 40,
                                   'max_feed_duration_secs': 0.1}) as session:
            yield session


def test_arithmetic_composes_powers_without_fitting_samples(sandbox):
    prompt = 'Return the sum of the squares of two numbers.\ndef f(a: int, b: int) -> int:'
    code = synthesize(prompt, ('assert f(1, 2) == 5', 'assert f(2, 4) == 20', 'assert f(3, 5) == 34'))
    assert code is not None
    assert sandbox.feed_run(code + 'f(b=-2, a=7)') == 53


def test_square_not_exponential_when_public_values_agree(sandbox):
    code = synthesize('Square the input number.\ndef square(n):',
                      ('assert square(2) == 4', 'assert square(4) == 16'))
    assert code is not None
    assert sandbox.feed_run(code + 'square(5)') == 25


def test_exact_public_ratios_do_not_force_floor_division(sandbox):
    code = synthesize('Return the quotient of a and b.\ndef ratio(a, b):',
                      ('assert ratio(12, 4) == 3', 'assert ratio(27, 3) == 9'))
    assert code is not None
    assert sandbox.feed_run(code + 'ratio(3, 2)') == 1.5


def test_geometry_accepts_literal_isclose_checks(sandbox):
    code = synthesize('Return the volume of a cone.\ndef capacity(r, h):', (
        'import math\nassert math.isclose(capacity(2, 3), 12.56637, rel_tol=0.00001)',
        'assert math.isclose(capacity(3, 2), 18.84956, rel_tol=0.00001)',
        'assert math.isclose(capacity(4, 6), 100.53096, rel_tol=0.00001)',
    ))
    assert code is not None
    assert sandbox.feed_run(code + 'capacity(1.5, 2.25)') == pytest.approx(5.301437602932776)


def test_reduction_combines_filter_and_deduplication(sandbox):
    code = synthesize('Return the sum of the distinct positive numbers.\ndef score(items):', (
        'assert score([2, 2, -4, 3, 0]) == 5',
        'assert score([-2, 5, 3, 3, -1]) == 8',
        'assert score([6, -1, -2, 6]) == 6',
    ))
    assert code is not None
    assert sandbox.feed_run(code + '(score([-2, 1, 1, 7, 7, 0]), score([]))') == (8, 0)


def test_nonrepeated_reduction_respects_examples(sandbox):
    code = synthesize('Compute the total of non-repeated entries.\ndef total(xs):', (
        'assert total([2,2,9]) == 11', 'assert total([5,7,7]) == 12', 'assert total([1,8]) == 9',
    ))
    assert code and sandbox.feed_run(code + 'total([-3,2,-3,1])') == 0


def test_uppercase_delimiter_handles_first_character_and_empty_string(sandbox):
    code = synthesize('Separate words on uppercase letters with spaces.\ndef words(s):', (
        "assert words('ForMe') == 'For Me'", "assert words('runNow') == 'run Now'",
        "assert words('Small') == 'Small'",
    ))
    assert code and sandbox.feed_run(code + "words(''), words('XMLName')") == ('', 'X M L Name')


def test_split_uses_runtime_delimiter(sandbox):
    code = synthesize('Split the string using a given delimiter.\ndef tokenize(text, sep):', (
        "assert tokenize('one::two', '::') == ['one', 'two']",
        "assert tokenize('red/blue/green', '/') == ['red', 'blue', 'green']",
    ))
    assert code is not None
    assert sandbox.feed_run(code + "tokenize('a~~b~', '~')") == ['a', '', 'b', '']


def test_split_keeps_case_of_literal_delimiter(sandbox):
    code = synthesize('Split on separator "<SEP>".\ndef parts(text):', (
        "assert parts('a<SEP>b') == ['a', 'b']",
        "assert parts('ok<SEP>') == ['ok', '']",
    ))
    assert code is not None
    assert sandbox.feed_run(code + "parts('xyz<sep>z<SEP>y<SEP>x')") == ['xyz<sep>z', 'y', 'x']


def test_unordered_public_check_retains_sequence_result(sandbox):
    code = synthesize('Find the words at least 3 characters long in a string.\ndef words(text):', (
        "assert set(words('ant or elk')) == set(['ant', 'elk'])",
        "assert set(words('a small bat')) == set(['small', 'bat'])",
    ))
    assert code is not None
    assert sandbox.feed_run(code + "words('tin a owl owl')") == ['tin', 'owl', 'owl']


def test_range_and_power_compose_for_reduction(sandbox):
    code = synthesize('Return the sum of the squares of the first n even natural numbers.\ndef seq(n):', (
        'assert seq(2) == 20', 'assert seq(3) == 56',
    ))
    assert code is not None
    assert sandbox.feed_run(code + 'seq(7)') == 560


@pytest.mark.parametrize('checks', [
    ('assert f(2) == 4',),
    ('assert f(2) == 4', 'assert f(2) == 5'),
    ('assert f(2) == 4', 'assert f(3) == 4'),
    ('assert f(2) == 4', 'assert other(3) == 9'),
    ('assert f(2) == 4', 'assert f(len("aaa")) == 9'),
    ('assert f(2) == 4', 'import os\nassert f(3) == 9'),
    ('assert f(2) == 4', 'assert f(3) == 9', 'assert f(4) == 100'),
])
def test_abstains_on_unsupported_or_uninformative_checks(checks):
    assert synthesize('Square a number.\ndef f(n):', checks) is None


def test_does_not_fit_answers_for_unrelated_task():
    assert synthesize('Return the nth prime number.\ndef f(n):', (
        'assert f(1) == 2', 'assert f(2) == 3', 'assert f(3) == 4',
    )) is None
