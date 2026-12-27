import csv
import json
from types import SimpleNamespace

from pipeline import week15_general, week15_splits
from pipeline.week12_data import Case
from pipeline.week12_policy import Draft, Request


MODES = tuple(f'm{i}' for i in range(7))
DRAFT = Draft('pass', True, True, False, 10, 2, 0)


def case(task, group, fold, *, run_id=0, failures=()):
    return Case(task, group, fold, run_id, 'code', 'format_only', Request.parse(task, False),
                dict.fromkeys(MODES, DRAFT), {m: int(m not in failures) for m in MODES},
                dict.fromkeys(MODES, .001), dict.fromkeys(MODES, .002))


def test_stress_drops_cross_dataset_groups_and_pins_each_held_model(monkeypatch, tmp_path):
    pilot = [case('input_shared', 'crux', 1), case('input_shared', 'crux', 1, run_id=1),
             case('input_only', 'input', 2), case('output_shared', 'crux', 1),
             case('output_only', 'output', 3), case('train', 'extra', 4),
             case('fix', 'a', 0, failures=('m0',)), case('harm', 'b', 0, failures=('m1',)),
             case('keep', 'a', 0)]
    datasets = {c.task_id: 'cruxeval_input' if c.task_id.startswith('input') else
                'cruxeval_output' if c.task_id.startswith('output') else 'humaneval' for c in pilot}

    def frozen(path):
        assert path == week15_splits.ROOT / 'tasks.jsonl'
        return [json.dumps(dict(task_id=task, dataset=dataset)) for task, dataset in datasets.items()]

    fits = []

    def fit(train, modes, *, held_model=None):
        assert modes == MODES
        purchases = []
        fits.append((held_model, [(c.task_id, c.run_id) for c in train], purchases))

        def route(req, get, *, first_model=''):
            task = req.prompt
            purchases.append((task, first_model))
            other_model = next(m for m in modes if m != held_model)
            first = first_model or (held_model if held_model and task != 'keep' else other_model)
            get(first)
            second = ''
            if held_model:
                second = other_model if first == held_model else held_model
                get(second)
            return SimpleNamespace(first=first, second=second, returned=second if second and task != 'keep' else first,
                                   risk=float(task == 'fix'), gain=0., reason='test', ood=task == 'fix',
                                   certain=task != 'keep', repair=0., harm=0., distance=0., second_risk=None)

        return SimpleNamespace(route=route)

    monkeypatch.setattr(week15_splits, '_frozen', frozen)
    monkeypatch.setattr(week15_general, 'fit_general', fit)
    out = tmp_path / 'stress'
    rows = {(r['holdout'], r['policy']): r for r in week15_splits.stress(pilot, out)}

    for dataset in sorted(set(datasets.values())):
        test = [c for c in pilot if datasets[c.task_id] == dataset]
        expected_train = {'cruxeval_input': {'output_only', 'train', 'fix', 'harm', 'keep'},
                          'cruxeval_output': {'input_only', 'train', 'fix', 'harm', 'keep'},
                          'humaneval': {'input_shared', 'input_only', 'output_shared', 'output_only'}}[dataset]
        matching, = [trained for held, trained, calls in fits
                     if held is None and calls == [(c.task_id, '') for c in test]]
        assert set(matching) == {(c.task_id, c.run_id) for c in pilot if c.task_id in expected_train}
        row = rows[dataset, 'general']
        assert row['n'] == len(test)
        assert row['train_n'] == len(matching)
        assert row['train_groups'] == len({c.group for c in pilot if c.task_id in expected_train})
        assert row['test_groups'] == len({c.group for c in test})
        assert row['overlap_dropped'] == {'cruxeval_input': 1, 'cruxeval_output': 2, 'humaneval': 0}[dataset]
        assert rows[dataset, 'first_only']['passed'] == row['first_passed']

    fold_train = [(c.task_id, c.run_id) for c in pilot if c.fold != 0]
    fold_test = [c.task_id for c in pilot if c.fold == 0]
    assert [held for held, _, _ in fits if held is not None] == list(MODES)
    _, _, full_fit_calls = next(entry for entry in fits if entry[:2] == (None, fold_train))
    assert full_fit_calls == [(task, '') for task in fold_test] + [(task, m) for m in MODES for task in fold_test]
    for held, training, calls in fits:
        if held is None:
            continue
        assert training == fold_train
        assert calls == [(task, held) for task in fold_test] + [(task, '') for task in fold_test]
        pinned = rows[held, 'held_pinned']
        assert (pinned['held_first'], pinned['held_second'], pinned['held_calls']) == (3, 0, 3)
        assert (pinned['train_groups'], pinned['test_groups'], pinned['test_fold']) == (4, 2, 0)
        free = rows[held, 'held_free']
        assert (free['held_first'], free['held_second'], free['held_calls'], free['held_returned']) == (2, 1, 3, 0)

    pinned = rows['m0', 'held_pinned']
    assert (pinned['passed'], pinned['fixes'], pinned['harms']) == (2, 1, 1)
    assert (pinned['full_fit_fixes'], pinned['full_fit_harms']) == (1, 1)
    assert (pinned['gate'], pinned['ood'], pinned['certain'], pinned['risk_brier']) == (1, 1, 2, 0.)
    assert (pinned['calls'], pinned['max_calls']) == (6, 2)
    first_only = rows['m0', 'first_only']
    assert (first_only['passed'], first_only['calls'], first_only['max_calls'], first_only['ood']) == (2, 3, 1, None)
    with (out / 'stress_summary.csv').open(newline='', encoding='utf8') as stream:
        exported = {(r['holdout'], r['policy']): r for r in csv.DictReader(stream)}
    assert len(exported) == 3 * 2 + 7 * 5
    assert exported['m0', 'held_pinned']['fixes'] == '1'
    assert exported['m0', 'held_free']['reference'] == 'full_fit_free'
