import pytest

from pipeline.adapters import _lcb_snippet
from pipeline.week13_wasi import BINARY, Sandbox
from pipeline.week14_program import ProgramGrader

# Public examples from LiveCodeBench test6: AtCoder abc388_d and LeetCode 3708.
STDIN = (
    ('4\n5 0 9 3', '2 0 10 5'),
    ('5\n4 6 7 2 5', '0 4 7 4 9'),
    ('10\n2 9 1 2 0 4 6 7 1 5', '0 2 0 0 0 4 7 10 4 10'),
)
FUNCTIONAL = (
    ('[[1, 2], [3, 4]]', '[1, 4]'),
    ('[[2, 1], [2, 1], [2, 1]]', '[2, 1, 2]'),
    ('[[1, 2, 3], [4, 5, 6], [7, 8, 9]]', '[1, 3, 5, 7, 9]'),
)
REFERENCE = '''
from typing import List

if __name__ == '__main__':
    import sys
    n, *stones = map(int, sys.stdin.buffer.read().split())
    end = [0] * (n + 1)
    active = 0
    for i, initial in enumerate(stones):
        active -= end[i]
        have = initial + active
        give = min(have, n - i - 1)
        stones[i] = have - give
        if give:
            active += 1
            end[i + give + 1] += 1
    print(*stones)

class Solution:
    def zigzagTraversal(self, grid: List[List[int]]) -> List[int]:
        return [cell for i, row in enumerate(grid)
                for j, cell in enumerate(row[::-1] if i % 2 else row)
                if (i * len(row) + j) % 2 == 0]
'''


def frozen(cases, method=''):
    return _lcb_snippet([{'input': given, 'output': answer,
                          'testtype': 'functional' if method else 'stdin'}
                         for given, answer in cases], method)


@pytest.fixture(scope='module')
def sandbox():
    if not BINARY.exists():
        pytest.skip('Install the pinned WASI interpreter via pipeline.week13_recovery')
    return Sandbox()


@pytest.fixture(scope='module')
def grader(sandbox):
    return ProgramGrader(sandbox)


def test_frozen_public_examples_must_all_pass(grader):
    stdin = frozen(STDIN)
    functional = frozen(FUNCTIONAL, 'zigzagTraversal')
    assert grader.score(REFERENCE, (stdin, functional)) == 'pass'
    assert grader.score("print('2 0 10 5')", (stdin,)) == 'failed'
    bad = REFERENCE.replace('row[::-1] if i % 2 else row', 'row')
    assert grader.score(bad, (stdin, functional)) == 'failed'


def test_large_scripts_and_output_avoid_argv_and_host_output_limits(grader):
    given = 'ab' * 1_050_001
    script = frozen(((given, given),))
    assert grader.score('print(input())', (script,)) == 'pass'


def test_exit_spoof_and_candidate_errors_do_not_report_pass(grader):
    stdin = frozen(STDIN[:1])
    functional = frozen(FUNCTIONAL[:1], 'zigzagTraversal')
    assert grader.score("print('pass'); raise SystemExit(0)", (stdin,)) == 'failed'
    assert grader.score("print('2 0 10 5'); raise SystemExit(0)", (stdin,)) == 'pass'
    assert grader.score('raise SystemExit(0)', (functional,)) == 'incomplete'
    assert grader.score('raise RuntimeError()', (functional,)) == 'failed'
    assert grader.score('', ()) == 'incomplete'
    with pytest.raises(ValueError, match='Unsupported LiveCodeBench grader'):
        grader.score('', ('assert CANDIDATE',))


def test_guest_has_no_host_files_or_env_and_cannot_block(grader, monkeypatch):
    monkeypatch.setenv('WEEK14_HOST_ONLY', 'outside')
    stdin = frozen((('x', 'safe'),))
    isolated = '''
import os
assert 'WEEK14_HOST_ONLY' not in os.environ
assert not os.path.exists('data/README.md')
print('safe')
'''
    assert grader.score(isolated, (stdin,)) == 'pass'
    assert grader.score('import time; time.sleep(600)', (stdin,)) == 'trap'
    assert grader.score('while True: pass', (stdin,)) == 'trap'


def test_repeated_score_reuses_verdict_without_instantiating(sandbox, monkeypatch):
    grader = ProgramGrader(sandbox)
    code = 'print(input())'
    scripts = (frozen((('hello', 'hello'),)),)
    assert grader.score(code, scripts) == 'pass'

    def setup_failure(*args):
        raise RuntimeError('linker setup failed')

    monkeypatch.setattr(sandbox.linker, 'get', setup_failure)
    assert grader.score(code, scripts) == 'pass'
    with pytest.raises(RuntimeError, match='linker setup failed'):
        grader.score(code + '\n', scripts)
