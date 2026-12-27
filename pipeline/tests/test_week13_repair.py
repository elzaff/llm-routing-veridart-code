import unittest

from pydantic_monty import Monty

from pipeline.week13_repair import PublicTask, check_source, choose_recovery, score, second_prompts

PUBLIC = 'def check(candidate):\n    assert candidate(3) == 4\ncheck(f)\n'


class RepairTest(unittest.TestCase):
    def test_public_pass_never_triggers_and_fresh_never_sees_draft(self):
        task = PublicTask('f', 'Define f.', PUBLIC)
        draft = 'def f(x): return "draft sentinel"'
        self.assertEqual(second_prompts(task, draft, 'pass'), {})
        repair, fresh = second_prompts(task, draft, 'AssertionError').values()
        self.assertIn(PUBLIC, repair)
        self.assertIn(PUBLIC, fresh)
        self.assertIn(draft, repair)
        self.assertIn('AssertionError', repair)
        self.assertNotIn('draft sentinel', fresh)
        self.assertNotIn('AssertionError', fresh)

    def test_repair_only_when_some_public_evidence_survives(self):
        task = PublicTask('f', 'Define f.', PUBLIC.replace('check(f)', '    assert candidate(5) == 6\ncheck(f)'))
        with Monty(max_processes=1) as pool:
            partial = 'def f(x): return 4'
            self.assertEqual(choose_recovery(pool, task, partial, 'AssertionError'), 'feedback_repair')
            self.assertEqual(choose_recovery(pool, task, 'def f(x): return 0', 'AssertionError'),
                             'independent_regeneration')
            self.assertEqual(choose_recovery(pool, task, partial, 'pass'), 'first_only')

    def test_restricted_scoring_isolates_candidate_names_and_files(self):
        checks = check_source([PUBLIC.replace('candidate(3)', 'int(candidate(3))')], 'f')
        with Monty(max_processes=1) as pool:
            self.assertEqual(score(pool, 'def f(x): return x + 1', 'f', checks), 'pass')
            spoof = 'def int(x): return 4\ndef f(x): return 0'
            self.assertEqual(score(pool, spoof, 'f', checks), 'AssertionError')
            read = 'def f(x): return open("week13_sandbox_canary").read()'
            self.assertEqual(score(pool, read, 'f', checks), 'PermissionError')
        with self.assertRaises(ValueError):
            check_source([PUBLIC.replace('check(f)', 'check(other)')], 'f')


if __name__ == '__main__':
    unittest.main()
