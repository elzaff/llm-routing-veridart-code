"""Freeze new, locally decoded coding tasks for onboarding and held-out replay."""
from __future__ import annotations

import ast
from contextlib import closing
from dataclasses import dataclass
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
from textwrap import indent
from time import perf_counter

from .prompts import extract_code
from .week12_data import Case
from .week12_policy import Draft, Request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'weeks/week15_pure_routing/results/general'
MODEL = ROOT / 'runs/week13_repair/raw/SmolLM2-360M-Instruct-Q4_K_M.gguf'
CPU = dict(n_ctx=1024, n_threads=2, n_threads_batch=2, n_gpu_layers=0, seed=15, chat_format='chatml')
LIMITS = dict(max_memory=2_000_000, max_recursion_depth=40, max_feed_duration_secs=0.10)
MODES = {
    'smollm2-direct': (48, 'Return only the requested Python function, without imports or Markdown.'),
    'smollm2-deliberate': (88, 'Consider edge cases before implementing the Python task. Return only the '
                          'requested function, without imports, Markdown, or explanation.'),
}


@dataclass(frozen=True, slots=True)
class Task:
    family: str
    signature: str
    rule: str
    checks: tuple[tuple[tuple, object], ...]

    @property
    def entry(self):
        return self.signature[4:].split('(', 1)[0]

    @property
    def prompt(self):
        return f'{self.signature}  # {self.rule}'

    @property
    def group(self):
        return f'fresh/{self.family}'


# These are independent specs, not variations of historical tasks. Split by family
# before generating. Only the signature and rule are sent to either model mode.
SPLITS = {
    'onboarding': (
        Task('time-bucket', 'def radio_slot(seconds):',
             'Return the 1-based slot of a nonnegative second, with slots of 15 seconds starting at second 0.',
             (((0,), 1), ((14,), 1), ((15,), 2), ((45,), 4), ((149,), 10))),
        Task('state-priority', 'def gate_state(opened, locked):',
             'Return "locked" if locked, else "open" if opened, else "shut". Both inputs are booleans.',
             (((True, True), 'locked'), ((False, True), 'locked'),
              ((True, False), 'open'), ((False, False), 'shut'))),
        Task('optional-format', 'def plaque_text(title, label):',
             'Return title alone if label is empty; otherwise return title, colon-space, and label. Preserve whitespace.',
             ((('Atlas', ''), 'Atlas'), (('Atlas', 'B'), 'Atlas: B'),
              (('', '  A'), ':   A'), ((' x ', ' '), ' x :  '))),
        Task('range-invariant', 'def crate_safe(weights, limit):',
             'Return whether every integer weight is positive and at most limit. An empty list is safe.',
             ((([], 0), True), (([1, 7, 3], 7), True), (([7, 8], 7), False),
              (([0], 7), False), (([-3, 1], 7), False))),
        Task('duplicate-count', 'def repeat_visits(names):',
             'Return the number of entries after the first occurrence of each string. Case matters.',
             ((([],), 0), ((['a', 'b', 'a', 'a', 'b'],), 3), ((['A', 'a'],), 0),
              ((['c', 'c', 'd'],), 1))),
        Task('sequence-rotation', 'def pallet_shift(items):',
             'Return the list rotated right once, moving the last item to the front. Leave empty lists empty.',
             ((([],), []), (([9],), [9]), (([1, 2, 3, 4],), [4, 1, 2, 3]),
              ((['oak', 'ash', 'oak', 'fir'],), ['fir', 'oak', 'ash', 'oak']))),
        Task('interval-intersection', 'def overlap_time(a, b, c, d):',
             'Return the length of overlap of integer intervals [a,b) and [c,d), or 0 if none. a <= b and c <= d.',
             (((1, 6, 4, 9), 2), ((0, 9, 3, 5), 2), ((5, 9, 1, 5), 0),
              ((-8, -4, -6, -2), 2), ((10, 10, 4, 18), 0))),
        Task('grid-distance', 'def tunnel_walk(x1, y1, x2, y2):',
             'Return the fewest horizontal or vertical unit steps between the two integer coordinate pairs.',
             (((0, 0, 0, 0), 0), ((3, 4, 0, 0), 7), ((-4, 1, -1, -2), 6), ((1, 5, 1, -1), 6))),
        Task('descending-range', 'def countdown(n):',
             'Return a list of integers from n down to 1 inclusive, or an empty list if n is less than 1.',
             (((4,), [4, 3, 2, 1]), ((1,), [1]), ((0,), []), ((-2,), []))),
        Task('pair-ordering', 'def sensor_pair(left, right):',
             'Return a tuple of the two integers, larger first. Keep duplicates.',
             (((2, 8), (8, 2)), ((7, 2), (7, 2)), ((5, 5), (5, 5)), ((-9, -2), (-2, -9)))),
        Task('middle-substring', 'def ribbon_center(s):',
             'Return the central character of odd-length s or the two central characters of even-length s. Empty gives empty.',
             ((('',), ''), (('q',), 'q'), (('flint',), 'i'), (('cobalt',), 'ba'), (('a b',), ' '))),
        Task('zero-padding', 'def lock_dial(n):',
             'Return the decimal integer n from 0 to 9999 as a four-character string with leading zeros as needed.',
             (((0,), '0000'), ((7,), '0007'), ((83,), '0083'), ((512,), '0512'), ((2026,), '2026'))),
    ),
    'test': (
        Task('whitespace-canonicalization', 'def quiet_label(s):',
             'Remove leading and trailing whitespace and replace each interior run of whitespace with one space.',
             ((('',), ''), ((' \t\n ',), ''), (('  Dune\tStone\n  Slate  ',), 'Dune Stone Slate'),
              (('already neat',), 'already neat'))),
        Task('threshold-search', 'def first_breach(values, limit):',
             'Return the first zero-based index whose integer value is strictly greater than limit, else -1.',
             ((([2, 5, 8, 9], 5), 2), (([8, 12], 7), 0), (([2, 3], 3), -1),
              (([], 0), -1), (([-3, -1], -2), 1))),
        Task('total-variation', 'def splash_total(widths):',
             'Sum the absolute differences of consecutive widths in a list of integers. Fewer than two widths gives 0.',
             ((([],), 0), (([8],), 0), (([1, 4, 2, 7],), 10), (([-2, -2, 1, 1],), 3))),
        Task('remainder-allocation', 'def bill_split(cents, people):',
             'Split nonnegative integer cents as evenly as possible into a list of people shares. Put larger shares first. people > 0.',
             (((11, 3), [4, 4, 3]), ((12, 3), [4, 4, 4]), ((2, 5), [1, 1, 0, 0, 0]),
              ((0, 3), [0, 0, 0]), ((7, 1), [7]))),
        Task('fixed-chunks', 'def shelf_rows(items, width):',
             'Split the list into consecutive lists of width items, keeping a final short list if needed. width > 0.',
             ((([], 2), []), (([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]]),
              ((['x', 'y'], 1), [['x'], ['y']]), (([1, 2, 3], 8), [[1, 2, 3]]),
              (([1, 2, 3, 4], 2), [[1, 2], [3, 4]]))),
        Task('lookup-default', 'def posted_price(prices, sku):',
             'Return the integer price for sku in the dictionary, or -1 if the string sku is missing. Zero is a valid price.',
             ((({}, 'Q'), -1), (({'Q': 0}, 'Q'), 0), (({'x': 8, 'y': 11}, 'y'), 11), (({'Q': 1}, 'q'), -1))),
        Task('clock-parsing', 'def minute_slot(clock):',
             'Convert a valid 24-hour clock string HH:MM to the integer number of minutes since midnight.',
             ((('00:00',), 0), (('00:09',), 9), (('03:40',), 220), (('12:05',), 725), (('23:59',), 1439))),
        Task('stable-ranking', 'def short_sign(words):',
             'Return the shortest string in the list, taking the earliest one if tied. Return None if empty.',
             ((([],), None), ((['later', 'by', 'at', 'over'],), 'by'), ((['or', 'then', ''],), ''),
              ((['one'],), 'one'))),
        Task('inclusive-square-sum', 'def square_sum(start, stop):',
             'Return the sum of the squares of integers from start to stop inclusive. Return 0 if start exceeds stop.',
             (((2, 4), 29), ((4, 2), 0), ((-2, 2), 10), ((7, 7), 49), ((-3, -2), 13))),
        Task('rectangle-perimeter-count', 'def border_cells(width, height):',
             'Count distinct border cells of a rectangle of nonnegative integer width and height. A zero dimension gives 0.',
             (((0, 6), 0), ((6, 0), 0), ((1, 5), 5), ((5, 1), 5),
              ((1, 1), 1), ((2, 4), 8), ((4, 5), 14))),
        Task('bitmask-toggle', 'def flip_switches(state, mask):',
             'Toggle each bit of the nonnegative integer state where mask has a 1. Return the resulting integer.',
             (((0, 0), 0), ((9, 0), 9), ((0, 10), 10), ((10, 6), 12), ((7, 7), 0), ((1, 64), 65))),
        Task('character-filter', 'def room_key(s):',
             'Remove the ASCII digits 0 through 9 and preserve all other characters in order.',
             ((('east-8-B09',), 'east--B'), ((' 007/a! ',), ' /a! '), (('123',), ''),
              (('bay²5',), 'bay²'), (('',), ''))),
        Task('sign-histogram', 'def score_bins(scores):',
             'Return a tuple counting negative, zero, and positive integers in the list, in that order.',
             ((([],), (0, 0, 0)), (([-8, 0, 4, 0, 2, 3],), (1, 2, 3)),
              (([2, 2],), (0, 0, 2)), (([-1, -1, -1],), (3, 0, 0)))),
        Task('column-reduction', 'def column_peaks(rows):',
             'For a rectangular list of integer lists, return a list of the column maxima in order. No columns gives [].',
             ((([],), []), (([[], []],), []), (([[-3, -2], [-9, -1]],), [-3, -1]),
              (([[1, 6, 0], [2, 4, 7]],), [2, 6, 7]), (([[3, 1]],), [3, 1]))),
        Task('substring-occurrences', 'def pattern_at(s, needle):',
             'Return the number of nonoverlapping occurrences of nonempty needle in s, matched left to right and case-sensitive.',
             ((('aaaaa', 'aa'), 2), (('', 'p'), 0), (('aba ba aba', 'aba'), 2),
              (('AaaA', 'a'), 2), (('cat', 'dog'), 0))),
        Task('strict-monotonicity', 'def can_stack(sizes):',
             'Return whether the list of integer sizes is strictly increasing. Empty or singleton lists are true.',
             ((([],), True), (([4],), True), (([-2, 0, 3],), True), (([1, 1, 3],), False),
              (([1, 3, 2],), False))),
    ),
}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode('utf8')


def _digest(data):
    return sha256(data).hexdigest()


def _spec_hash():
    # repr preserves tuple/list distinctions that matter to the checker.
    return _digest(_json({split: [(t.family, t.prompt, repr(t.checks)) for t in tasks]
                          for split, tasks in SPLITS.items()}))


def _syntax(code):
    if code.strip() and len(code) <= 4096:
        try:
            tree = ast.parse(code)
            compile(tree, '<submission>', 'exec', dont_inherit=True)  # Parse and compile, never run.
            return tree
        except (SyntaxError, ValueError, RecursionError):
            pass
    return None


def grade(pool, task, code):
    """Check hidden behavior inside Monty, separately from routing-visible syntax."""
    from pydantic_monty import MontyRuntimeError, MontySyntaxError

    tree = _syntax(code)
    if tree is None or len(tree.body) != 1:
        return False
    fn = tree.body[0]
    if not isinstance(fn, ast.FunctionDef) or fn.name != task.entry or fn.decorator_list:
        return False
    if any(isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.Global, ast.Nonlocal))
           or isinstance(node, ast.Attribute) and node.attr.startswith('_')
           or isinstance(node, ast.Name) and node.id.startswith('_fresh_') for node in ast.walk(fn)):
        return False

    # No external callbacks or OS. Candidate locals cannot replace the assertions.
    # All expected outputs are builtin scalars/lists/tuples; repr also distinguishes
    # bool from int and lists from tuples without exporting candidate objects.
    program = (f'def _fresh_wrapper():\n{indent(ast.unparse(fn), "    ")}\n'
               f'    return {task.entry}\n_fresh_call = _fresh_wrapper()\n')
    for args, expected in task.checks:
        program += f'assert repr(_fresh_call(*{args!r})) == repr({expected!r})\n'
    try:
        with pool.checkout(limits=LIMITS) as session:
            session.feed_run(program, inputs={})
    except (MontySyntaxError, MontyRuntimeError):
        return False
    return True


def _draft(row):
    code = extract_code(row['raw'])
    syntax = _syntax(code) is not None
    usage = row['usage']
    return Draft(code, syntax, syntax, row['finish_reason'] == 'length',
                 usage['prompt_tokens'], usage['completion_tokens'], 0)


def _decode(llm, pool, split, task, mode):
    cap, system = MODES[mode]
    response = llm.create_chat_completion(
        messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': task.prompt}],
        max_tokens=cap, temperature=0, seed=CPU['seed'],
    )
    choice = response['choices'][0]
    raw = choice['message']['content']
    return dict(split=split, group=task.group, mode=mode, raw=raw, raw_sha256=_digest(raw.encode('utf8')),
                usage=response['usage'], finish_reason=choice['finish_reason'],
                passed=grade(pool, task, extract_code(raw)))


def load_fresh() -> tuple[list[Case], list[Case]]:
    """Load frozen observations without a model, grader, or profile fit."""
    manifest = json.loads((OUT / 'fresh_manifest.json').read_bytes())
    raw = (OUT / 'fresh_generations.jsonl').read_bytes().replace(b'\r\n', b'\n')
    if (manifest['schema'] != 1 or manifest['spec_sha256'] != _spec_hash()
            or manifest['modes'] != {name: list(settings) for name, settings in MODES.items()}
            or manifest['generations_sha256'] != _digest(raw)):
        raise ValueError('Fresh benchmark spec, mode configuration, or artifact digest changed')
    cases = {task.group: Case(task.group, task.group, fold, 0, 'function_writing', 'hidden_only',
                              Request.parse(task.prompt, False), {}, {}, {}, {})
             for fold, tasks in enumerate(SPLITS.values()) for task in tasks}
    for row in map(json.loads, raw.splitlines()):
        case = cases[row['group']]
        mode = row['mode']
        usage = row['usage']
        if (row['split'] != tuple(SPLITS)[case.fold] or mode not in MODES or mode in case.drafts
                or type(row['passed']) is not bool or row['raw_sha256'] != _digest(row['raw'].encode('utf8'))
                or not 0 <= usage['completion_tokens'] <= MODES[mode][0]
                or usage['prompt_tokens'] <= 0
                or usage['total_tokens'] != usage['prompt_tokens'] + usage['completion_tokens']):
            raise ValueError(f'Inconsistent fresh generation: {case.group}/{mode}')
        case.drafts[mode] = _draft(row)
        case.truth[mode] = int(row['passed'])
        case.api[mode] = case.gpu[mode] = 0.0
    if any(case.drafts.keys() != MODES.keys() for case in cases.values()):
        raise ValueError('Fresh artifact does not cover every task in both modes')
    return ([cases[t.group] for t in SPLITS['onboarding']], [cases[t.group] for t in SPLITS['test']])


def main():
    from llama_cpp import Llama
    from pydantic_monty import Monty

    from .week13_repair import MODEL_BYTES, MODEL_HASH

    start = perf_counter()
    with MODEL.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    if digest != MODEL_HASH or MODEL.stat().st_size != MODEL_BYTES:
        raise ValueError('Unexpected Week 13 model weights')

    rows = []
    with closing(Llama(model_path=str(MODEL), verbose=False, **CPU)) as llm, Monty(max_processes=1) as pool:
        for split, tasks in SPLITS.items():
            for task in tasks:
                for mode in MODES:
                    rows.append(_decode(llm, pool, split, task, mode))
            print(f'{split}: {len(tasks)} tasks, {len(tasks) * len(MODES)} generations', flush=True)

    raw = b''.join(_json(row) + b'\n' for row in rows)
    manifest = dict(
        schema=1, spec_sha256=_spec_hash(), generations_sha256=_digest(raw), modes=MODES,
        model=dict(file=MODEL.name, sha256=digest, bytes=MODEL_BYTES, backend=version('llama-cpp-python'),
                   temperature=0, **CPU),
        sandbox=dict(version=version('pydantic-monty'), max_processes=1, **LIMITS),
        tasks={split: len(tasks) for split, tasks in SPLITS.items()}, generations=len(rows),
        tokens={key: sum(row['usage'][key] for row in rows) for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'fresh_generations.jsonl').write_bytes(raw)
    (OUT / 'fresh_manifest.json').write_bytes((json.dumps(manifest, indent=2) + '\n').encode('utf8'))
    print(json.dumps(manifest, indent=2))
    print(f'Elapsed: {perf_counter() - start:.1f} s')


if __name__ == '__main__':
    main()
