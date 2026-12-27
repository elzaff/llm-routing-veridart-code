import unittest

from pipeline.week12_policy import Draft, Request
from pipeline.week13_verify import inspect_draft, metamorphic_status


def draft(code, *, compile_ok=True, truncated=False):
    return Draft(code, compile_ok, compile_ok, truncated, 0, 0, 0)


def fragment(setup, target='result', contract=''):
    prompt = (f'Problem:\n{contract}\nA:\n```python\n{setup}\n```\n'
              f'{target} = ... # put solution in these variables\nBEGIN SOLUTION\n<code>')
    return Request.parse(prompt, False)


class FragmentTests(unittest.TestCase):
    def test_only_the_actual_setup_supplies_names(self):
        req = fragment('import numpy as np\nx, y = load_data()', contract='Example: `wrong = 3`.')
        self.assertEqual(inspect_draft(req, draft('result = np.add(x, y)')), ())
        self.assertEqual(inspect_draft(req, draft('result = np.add(wrong, y)')), ('unknown_name',))
        self.assertEqual(inspect_draft(req, draft('result = np.add(x, y')), ('syntax_error',))

    def test_multi_target_and_replacing_placeholder(self):
        req = fragment('data = load_data()', 'a, b')
        self.assertEqual(inspect_draft(req, draft('a, b = data')), ())
        self.assertEqual(inspect_draft(req, draft('a = b = data')), ())
        self.assertEqual(inspect_draft(req, draft('a, b = data[0], ...')), ('missing_target',))
        self.assertEqual(inspect_draft(req, draft('a = ...\na, b = data')), ())
        self.assertEqual(inspect_draft(req, draft('a = data')), ('missing_target',))
        self.assertEqual(inspect_draft(req, draft('a = data\nb: int')), ('missing_target',))
        self.assertEqual(inspect_draft(req, draft('a, b = data\nb: int')), ())

    def test_missing_setup_does_not_make_names_unknown(self):
        req = Request.parse('Use the setup code above.\nresult = ... # put solution in this variable', False)
        self.assertEqual(inspect_draft(req, draft('result = upstream + other')), ())
        self.assertEqual(inspect_draft(req, draft('result = tmp + upstream\ntmp = 1')), ('unbound_name',))

    def test_eager_unbound_local_and_lexical_scopes(self):
        req = fragment('vals = load_data()')
        self.assertEqual(inspect_draft(req, draft('def f():\n    v = x\n    x = 1\n    return v\nresult = f()')), ('unbound_name',))
        good = 'def f(x):\n    return [x + k for k in vals]\nresult = f(2)'
        self.assertEqual(inspect_draft(req, draft(good)), ())
        lazy = 'def f():\n    v = False and x\n    x = 1\n    return v\nresult = f()'
        self.assertEqual(inspect_draft(req, draft(lazy)), ())

    def test_dependencies_classify_explicit_environment_and_stdlib(self):
        req = fragment('import environment_package as ep\nx = load_data()')
        good = 'from sklearn.preprocessing import scale\nimport math\nimport environment_package\nresult = scale(x)'
        self.assertEqual(inspect_draft(req, draft(good)), ())
        bad = 'import absent_extra as ext\nresult = ext.work(x + typo)'
        self.assertEqual(inspect_draft(req, draft(bad)), ('forbidden_dependency', 'unknown_name'))

    def test_third_party_modules_must_match_grader_or_setup(self):
        req = fragment('import pandas as pd')
        self.assertEqual(inspect_draft(req, draft('import dask.dataframe as dd\nresult = dd.DataFrame()')),
                         ('forbidden_dependency',))
        self.assertEqual(inspect_draft(fragment('import dask'), draft('import dask\nresult = dask.compute()')), ())

    def test_explicit_type_and_shape_only(self):
        setup = 'import numpy as np\nx = load_data()'
        req = fragment(setup, contract='result: np.ndarray\nresult: shape (2, 3)')
        self.assertEqual(inspect_draft(req, draft('result = np.zeros((2, 3))')), ())
        self.assertEqual(inspect_draft(req, draft('result = np.zeros((3, 2))')), ('shape_mismatch',))
        self.assertEqual(inspect_draft(req, draft('result = [1, 2, 3]')), ('shape_mismatch', 'type_mismatch'))
        self.assertEqual(inspect_draft(req, draft('result = x.reshape(3, 2)')), ())
        known = 'import numpy as np\nx = np.array([1, 2, 3, 4, 5, 6])'
        req = fragment(known, contract='Output shape must be (2, 3).')
        self.assertEqual(inspect_draft(req, draft('result = x.reshape(3, 2)')), ('shape_mismatch',))
        self.assertEqual(inspect_draft(fragment(setup), draft('result = [1, 2, 3]')), ())

    def test_columns_known_only_from_explicit_schema(self):
        setup = "import pandas as pd\ndf = pd.DataFrame({'actual': [1]})"
        req = fragment(setup)
        self.assertEqual(inspect_draft(req, draft("result = df['typo']")), ('column_mismatch',))
        self.assertEqual(inspect_draft(req, draft("df['new'] = 1\nresult = df['new']")), ())
        self.assertEqual(inspect_draft(req, draft("copy = df\ncopy['new'] = 1\nresult = df['new']")), ())
        self.assertEqual(inspect_draft(fragment(setup, 'df'), draft("df['new'] = 1")), ())
        self.assertEqual(inspect_draft(fragment('df = load_data()'), draft("result = df['possible']")), ())
        # df within the comprehension is not the public setup frame.
        req = fragment(setup + '\nframes = load_data()')
        self.assertEqual(inspect_draft(req, draft("result = [df['other'] for df in frames]")), ())
        req = fragment(setup, contract="list(result.columns) == ['actual']")
        self.assertEqual(inspect_draft(req, draft("result = pd.DataFrame({'wrong': [1]})")), ('column_mismatch',))

    def test_sol_start_uses_unfenced_setup(self):
        req = Request.parse('import matplotlib.pyplot as plt\nx = [1, 2]\n# SOLUTION START', False)
        self.assertEqual(inspect_draft(req, draft('plt.plot(x)')), ())
        self.assertEqual(inspect_draft(req, draft('plt.plot(y)')), ('unknown_name',))


class MetamorphicTests(unittest.TestCase):
    def test_completed_relation_pass_and_violation(self):
        req = Request('Write a function to convert a list to a tuple.\ndef list_tuple(listx):', 'function', True)
        good = draft('def list_tuple(listx):\n    return tuple(listx)')
        bad = draft('def list_tuple(listx):\n    return tuple(reversed(listx))')
        self.assertEqual(metamorphic_status(req, good), 'pass')
        self.assertEqual(metamorphic_status(req, bad), 'violation')
        self.assertEqual(inspect_draft(req, good), ())
        self.assertEqual(inspect_draft(req, bad), ('metamorphic_violation',))
        self.assertEqual(inspect_draft(req, bad, metamorphic=False), ())

    def test_gcd_catches_symmetric_but_non_euclidean_function(self):
        req = Request('Return the greatest common divisor of two positive integers.\ndef common(x,y):',
                      'function', True)
        self.assertEqual(metamorphic_status(req, draft('def common(x,y): return x+y')), 'violation')
        self.assertEqual(metamorphic_status(req, draft('def common(x,y):\n    while y: x,y=y,x%y\n    return x')), 'pass')

    def test_declines_unsupported_truncated_and_run_errors(self):
        req = Request('Write a function to convert a list to a tuple.\ndef f(x):', 'function', True)
        self.assertEqual(metamorphic_status(req, draft('def f(x): return tuple(x)', truncated=True)), 'abstain')
        self.assertEqual(metamorphic_status(req, draft('def f(x): return 1 // 0')), 'abstain')
        self.assertEqual(metamorphic_status(req, draft('def f(x):\n    while True: pass')), 'abstain')
        unsupported = Request('Write a function to return a reversed tuple.\ndef f(x):', 'function', True)
        self.assertEqual(metamorphic_status(unsupported, draft('def f(x): return tuple(x)')), 'abstain')


if __name__ == '__main__':
    unittest.main()
