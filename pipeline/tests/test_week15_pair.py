from dataclasses import replace

import pytest

from pipeline.schema import TASK_TYPES, Task
from pipeline.week12_policy import Draft, EXPERT, FAST, THINK
from pipeline.week15_pair import choose, summarize


def test_cached_comparator_is_not_a_free_vote():
    t = Task('one', 'independent', 'function_writing', '', description='Convert to integer.',
             signature='def convert(x):', sample_tests=['assert convert(1)==1'],
             metadata={'sample_source':'example_test'})
    ok = Draft('def convert(x): return int(x)', True, True, False, 32, 12, 0)
    drafts = {EXPERT: ok}
    assert choose(t, drafts) == (THINK, None)
    drafts[THINK] = ok
    need, decision = choose(t, drafts)
    assert not need and decision['calls'] == [THINK] and decision['returned'] == THINK
    assert choose(replace(t, tests=['assert False'],reference_solution='wrong'), drafts)[1] == decision
    drafts[THINK] = replace(ok, valid=False)
    assert choose(t, drafts)[1]['calls'] == [THINK,EXPERT]
    drafts[THINK] = replace(ok, code='', truncated=True)
    assert choose(t, drafts) == (FAST, None)
    drafts[FAST] = ok
    assert choose(t, drafts)[1]['calls'] == [THINK,FAST]


def test_paired_exact_and_shared_generation_accounting():
    rows = [dict(task_id=f'{kind}/{i}',kind=kind,passed=True,expert=True,first_passed=True,
                 calls=[EXPERT],tokens=10,expert_tokens=10) for kind in TASK_TYPES for i in range(20)]
    result = summarize(rows)
    assert result['exact_p']==1 and result['paired_ci95_pp']==[0,0] and result['generations']==100
    for row in rows[:6]:
        row.update(expert=False,calls=[THINK,FAST])
    result = summarize(rows)
    assert result['exact_p']==0.03125 and result['delta_pp']==6
    assert result['generations']==112 and result['calls']==106
    with pytest.raises(ValueError):
        summarize(rows[:-1] + [rows[0]])
