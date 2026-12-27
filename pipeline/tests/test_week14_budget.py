import json

import pytest

from pipeline import week14_budget as budget


def test_second_call_gets_a_real_token_limit():
    assert [budget.second_model_budget(kind) for kind in budget.FAILURES] == [24576, 16384, 16384]
    with pytest.raises(ValueError, match='Unknown first failure'):
        budget.second_model_budget('public_pass')


def test_prefix_uses_public_checks_without_overstating_sandbox_abstentions():
    scripts = ('public example',)

    def check(code, tests):
        assert (code, tests) == ('print(1)', scripts)
        return 'pass'

    def forbidden(*_):
        pytest.fail('Invalid or empty Python must not reach public execution')

    assert budget.public_evidence('length', '', scripts, forbidden) == 'truncated'
    assert budget.public_evidence('stop', '', scripts, forbidden) == 'syntax'
    assert budget.public_evidence('stop', 'return 1', scripts, forbidden) == 'syntax'
    assert budget.public_evidence('length', '```python\nprint(1)\n```', scripts, check) == 'prefix_public_pass'
    assert budget.public_evidence('stop', 'print(1)', scripts, lambda *_: 'trap') == 'unverified'
    assert budget.public_evidence('stop', 'print(1)', scripts, lambda *_: 'failed') == 'public_failure'


def test_cap_is_committed_before_the_high_stream_is_observed():
    def forbidden():
        pytest.fail('Unpurchased stream observed')

    adaptive = budget.second_model_budget
    for evidence in ('syntax', 'public_failure'):
        assert budget.plan(evidence, forbidden, resume=True, fallback=adaptive) == budget.Plan(16384, 16384, evidence)
    assert budget.plan('prefix_public_pass', forbidden, resume=True, fallback=adaptive) == budget.Plan(16384)
    assert budget.plan('truncated', forbidden, fallback=adaptive) == budget.Plan(16384, 24576, 'truncated')
    assert budget.plan('truncated', lambda: 'stop', resume=True, fallback=adaptive) == budget.Plan(24576, resumed=True)
    assert budget.plan('truncated', lambda: 'length', resume=True, fallback=adaptive) == budget.Plan(
        24576, 24576, 'truncated', resumed=True)


def test_prefix_evidence_does_not_use_archived_grades_or_24k_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(budget, '_REPEATS', range(1))
    model, task = budget.FIRST, 'task'
    root = tmp_path / model
    root.mkdir()
    path = root / '7.json'
    low = dict(max_tokens=budget.LOW, seed=7, finish_reason='stop', full_tests_ok=False)
    frozen = {(model, task, 0, budget.LOW): low}
    answer = 'print(1)'

    def project(grade, high):
        path.write_text(json.dumps({'rows': [dict(low, answer=answer, full_tests_ok=grade), high]}), encoding='utf8')
        return budget._prefix_evidence(frozen, [task], [model], tmp_path, {task: ('example',)}, lambda *_: 'failed')

    evidence, digest = project(False, {'answer': 'bad', 'full_tests_ok': False})
    assert evidence == {(model, task, 0): 'public_failure'}
    assert project(True, {'answer': 'good', 'full_tests_ok': True}) == (evidence, digest)


def test_replay_purchases_caps_and_matches_controls_on_same_requests(monkeypatch):
    monkeypatch.setattr(budget, 'BOOTSTRAPS', 100)
    tasks = ['needs_tokens', 'bad_answer']
    runs, signals = {}, {}
    for model in budget._MODELS:
        for task in tasks:
            for rep in budget._REPEATS:
                signals[model, task, rep] = 'truncated' if task == 'needs_tokens' else 'public_failure'
                for cap in (budget.LOW, budget.HIGH):
                    fallback_high = model == budget.SECOND and cap == budget.HIGH
                    seconds = (20 if task == 'needs_tokens' else 30) if fallback_high else 10
                    runs[model, task, rep, cap] = dict(
                        full_tests_ok=fallback_high and task == 'needs_tokens', output_tokens=cap,
                        seconds=seconds, wall_seconds=seconds * 2,
                        finish_reason='length' if task == 'needs_tokens' and cap == budget.LOW else 'stop')

    summaries, paired, trace = budget.analyze(runs, tasks, signals)

    def primary(row):
        return (row['evidence'], row['mode'], row['first_model'], row['second_model']) == (
            'public_prefix', 'fallback', budget.FIRST, budget.SECOND)

    policies = {r['policy']: r for r in summaries if primary(r)}
    real = policies['adaptive']
    assert (real['calls'], real['output_tokens'], real['active_seconds'], real['passed']) == (12, 221184, 150, 3)
    assert policies['fixed_24k']['passed'] == real['passed']
    same_budget = policies['nominal_cap_matched']
    assert same_budget['allocated_tokens'] == real['allocated_tokens']
    assert same_budget['accuracy'] == 0.25
    same_time = policies['active_time_matched']
    assert same_time['active_seconds'] == real['active_seconds']
    assert same_time['accuracy'] == pytest.approx(1 / 6)
    interval = next(r for r in paired if primary(r) and r['reference'] == 'nominal_cap_matched')
    assert (interval['delta_accuracy_pp'], interval['low_accuracy_pp'], interval['high_accuracy_pp']) == (25, 0, 25)
    assert {r['task_id']: r['second_cap'] for r in trace if primary(r)} == {
        'needs_tokens': 24576, 'bad_answer': 16384,
    }
    resumed = next(r for r in summaries if r['evidence'] == 'truncation_only' and r['mode'] == 'single_model'
                   and r['first_model'] == budget.FIRST and r['policy'] == 'adaptive')
    assert (resumed['calls'], resumed['resumed'], resumed['active_seconds']) == (6, 3, 60)
