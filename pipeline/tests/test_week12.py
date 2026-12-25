"""Guardrails for the offline two-call benchmark."""
from dataclasses import replace

import numpy as np
import pytest

from pipeline.week12 import bill, replay_one, retry
from pipeline.week12_data import Case, group_key, public_draft
from pipeline.week12_policy import Decision, Draft, EXPERT, FAST, THINK, Request, fit_routers


def sample(fold, valid):
    req = Request.parse('Write a function', True)
    drafts = {m: Draft('return 2', m == EXPERT or valid, True, False, 17, 5, 0)
              for m in (FAST, THINK, EXPERT)}
    return Case(str(fold), str(fold), fold, 0, 'function_writing', 'test_list', req, drafts,
                {FAST: int(valid), THINK: 0, EXPERT: 1}, {FAST: 1., EXPERT: 5., THINK: 2.},
                {FAST: 3., EXPERT: 7., THINK: 4.})


def test_public_inputs_hide_full_errors_and_unavailable_tests():
    row = dict(compile_ok=True, sample_tests_ok=False, finish_reason='stop', output_tokens=10,
               max_tokens=100, reasoning_tokens=2, prompt_tokens=5, full_tests_ok=False,
               passed_tests=0, error='secret failure')
    alternate = dict(row, full_tests_ok=True, passed_tests=1, error='')
    assert public_draft(row, 'x', True) == public_draft(alternate, 'x', True)
    assert not public_draft(row, 'x', True).valid
    assert public_draft(row, 'x', False).valid
    case = sample(1, False).restricted(no_list=True)
    assert not case.has_tests and case.drafts[FAST].valid


def test_origin_numbers_are_local_to_library():
    def origin(i, lib):
        return group_key(dict(dataset='ds1000', task_id=f'ds1000/{i}',
                              metadata={'group': 'ds1000/42', 'library': lib}))
    assert origin(42, 'Pandas') == origin(43, 'Pandas') != origin(553, 'Matplotlib')


def test_no_unpaid_or_duplicate_candidate():
    c = sample(3, True)
    with pytest.raises(ValueError, match='unpurchased'):
        bill(c, Decision(FAST, '', EXPERT, 0.), c)
    with pytest.raises(ValueError, match='different sample'):
        bill(c, Decision(FAST, FAST, FAST, 0.), c)
    assert bill(c, Decision(FAST, EXPERT, FAST, 0.), c) == (1, 6., 10.)


def test_retry_uses_new_draw_and_charges_both():
    case = sample(2, False)
    case.drafts[EXPERT] = replace(case.drafts[EXPERT], valid=False)
    case.truth[EXPERT] = 0
    other = replace(sample(2, True), run_id=1)
    result = replay_one(case, lambda c, get: retry(c, get, EXPERT), EXPERT, 'retry', other)
    assert (result['passed'], result['reference'], result['api'], result['second_run']) == (1, 0, 10., 1)


def test_purchased_evidence_only_and_roundtrip(tmp_path):
    train = [sample(i, i % 2 == 0) for i in range(4)]
    model = fit_routers(train, (FAST, THINK, EXPERT), EXPERT)['gain']
    model.save(tmp_path / 'model.json')
    model = type(model).load(tmp_path / 'model.json')
    c = sample(9, False)
    reference = model.route(c.request, c.drafts.__getitem__)
    assert reference.returned == EXPERT and reference.first == FAST
    c.truth = {m: 1-y for m, y in c.truth.items()}
    c.api = {m: 1000 for m in c.api}
    assert reference == model.route(c.request, c.drafts.__getitem__)
    # A known valid incumbent with negative predicted gains buys no alternative.
    model.value.weights.fill(0)
    model.value.intercept = np.full(3, -0.2)
    d = sample(9, True)
    only = {FAST: d.drafts[FAST]}
    assert model.route(d.request, only.__getitem__).returned == FAST
