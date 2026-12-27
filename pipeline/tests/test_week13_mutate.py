from textwrap import dedent

from pydantic_monty import Monty
import pytest

from pipeline.week13_mutate import repair
from pipeline.week13_repair import score


@pytest.fixture(scope='module')
def pool():
    with Monty(max_processes=1) as monty:
        yield monty


def _example(entry, *assertions):
    return 'def check(candidate):\n' + ''.join(f'    assert {test}\n' for test in assertions) + f'check({entry})\n'


@pytest.mark.parametrize(('entry', 'source', 'assertions'), [
    ('qualifying', '''
        def qualifying(rows):
            def eligible(row):
                return row[0] > row[1] and row[1] >= 0
            total = 0
            for row in rows:
                if row:
                    total += 1
            return total
     ''', ('candidate([(2, 0), (0, 2), (3, -1)]) == 1',
           'candidate([(2, 1), (3, 2)]) == 2', 'candidate([]) == 0')),
    ('by_variety', '''
        def by_variety(words):
            """Order by number of distinct letters, breaking ties alphabetically."""
            return sorted(words, key=len)
     ''', ("candidate(['ca', 'bbbbb', 'aba', 'a']) == ['a', 'bbbbb', 'aba', 'ca']",
           "candidate(['aaa', 'ba', 'ab', 'b']) == ['aaa', 'b', 'ab', 'ba']")),
    ('most_varied', '''
        def most_varied(words):
            """Return the word with most distinct letters; ties go to the lexicographically smallest."""
            return max(words, key=lambda word: len(set(word)))
     ''', ("candidate(['eec', 'cda', 'abc']) == 'abc'",
           "candidate(['aba', 'baa', 'cab']) == 'cab'")),
    ('last_varied', '''
        def last_varied(words):
            """Use the most distinct letters; ties go to the alphabetically first word."""
            return sorted(words, key=lambda word: len(set(word)))[-1]
     ''', ("candidate(['abc', 'cda', 'eec']) == 'abc'",
           "candidate(['aaa', 'bca', 'abc']) == 'abc'",
           "candidate(['abc', 'a', 'bb']) == 'abc'")),
    ('route', '''
        def route(qty):
            if qty % 3 != 0:
                return -qty
            elif qty % 3 == 1 and qty > 0:
                return qty * 2
            return qty
     ''', ('candidate(3) == 6', 'candidate(4) == -4', 'candidate(-3) == -3',
           'candidate(6) == 12')),
    ('add_through', '''
        def add_through(stop):
            total = 0
            for i in range(1, stop):
                total += i
            return total
     ''', ('candidate(0) == 0', 'candidate(2) == 3', 'candidate(5) == 15')),
    ('labelled', '''
        def labelled(label, size):
            return size, label
     ''', ("candidate('short', 2) == ('short', 2)",
           "candidate('longer', 100) == ('longer', 100)")),
    ('first', '''
        def first(items):
            return items[-1]
     ''', ('candidate([5, 10, 15]) == 5', 'candidate([7]) == 7')),
], ids=['unused-predicate', 'distinct-cardinality', 'max-tie', 'last-tie',
        'unreachable-elif', 'range-boundary', 'tuple-swap', 'negative-index'])
def test_repairs_public_examples(pool, entry, source, assertions):
    checks = _example(entry, *assertions)
    buggy = dedent(source)
    prompt = f'Repair this function:\n\n```python\n{buggy}```\n\n```python\n{checks}\n```\n'
    assert score(pool, buggy, entry, checks) == 'AssertionError'
    fixed = repair(pool, prompt, (checks,))
    assert fixed is not None
    assert score(pool, fixed, entry, checks) == 'pass'


def test_restores_reachable_else_and_sort_key_without_docstring(pool):
    code = 'def cost(n):\n    if n%5==0: return 1\n    elif n%5!=0: return 2\n    else: return 3'
    examples = _example('cost', 'candidate(5)==1', 'candidate(12)==2', 'candidate(7)==3')
    result = repair(pool, code, (examples,))
    assert result and score(pool, result, 'cost', _example('cost', 'candidate(18)==2', 'candidate(11)==3')) == 'pass'
    code = 'def top(rows): return sorted(rows)[0]'
    checks = _example('top', "candidate(['aa','zzz','ab']) == 'ab'", "candidate(['ab','cad']) == 'cad'")
    result = repair(pool, code, (checks,))
    assert result and score(pool, result, 'top', _example('top', "candidate(['adc','aa','abb']) == 'adc'")) == 'pass'


def test_assert_list_must_pass_in_full(pool):
    buggy = 'def f(x): return x - 1'
    assert repair(pool, buggy, ('assert f(2) == 3', 'assert f(5) == 6')) is not None
    assert repair(pool, buggy, ('assert f(2) == 3', 'assert f(2) == 4')) is None
    assert repair(pool, buggy, ('assert f(2) == 1',)) is None


def test_declines_missing_or_unsupported_checks(pool):
    buggy = 'def f(x): return x - 1'
    assert repair(pool, buggy, ()) is None
    assert repair(pool, buggy, ('def check(candidate):\n    pass\ncheck(f)',)) is None
    assert repair(pool, buggy, (_example('other', 'candidate(5) == 6'),)) is None


def test_does_not_execute_candidate_on_host(pool, tmp_path):
    marker = tmp_path / 'unsafe.txt'
    buggy = f'def f(x):\n    open({str(marker)!r}, "w").write("unsafe")\n    return x - 1'
    assert repair(pool, buggy, (_example('f', 'candidate(5) == 6'),)) is None
    assert not marker.exists()
