"""Authored Week 15 screening set, not a resample of the historical benchmarks.

Only render_prompt(task) is sent to a decoder. Expected values are computed
from trusted reference functions here, never by running a model response.
"""
from collections import Counter
from copy import deepcopy
from inspect import getsource
from textwrap import dedent, indent

from .schema import Task, TASK_TYPES


def _task(name, kind, description, reference, tests, sample='', signature='', **metadata):
    source = 'example_test' if sample else 'format_only'
    return Task(f'holdout15/{name}', 'authored15', kind, description, description=description,
                signature=signature, examples=sample, sample_tests=[sample] if sample else [],
                tests=tests, reference_solution=reference, metadata=dict(sample_source=source, **metadata))


def _function(fn, description, cases, *, bug='', algorithm=False):
    source = getsource(fn).rstrip()
    signature, body = source.split('\n', 1)
    name = fn.__name__
    call = name
    kind = 'function_writing'
    if algorithm:
        kind = 'algorithm'
        signature = 'class Solution:\n    ' + signature.replace('(', '(self, ', 1)
        source = signature + '\n' + indent(body.replace(name + '(', 'self.' + name + '('), '    ')
        call = 'Solution().' + name
        description += ' Implement this method on class Solution.'
    if bug:
        kind = 'bug_fixing'
        description = (f'The function `{name}` below has a bug. Return the complete corrected function. '
                       f'{description}\n\n```python\n{signature}\n{indent(bug, "    ")}\n```')
        signature = ''
    checks = []
    for args in cases:
        expression = call + '(' + ', '.join(map(repr, args)) + ')'
        checks.append(f'assert {expression} == {fn(*args)!r}')
    return _task(name, kind, description, source, checks[1:], checks[0], signature)


def _fragment(fn, description, inputs):
    name = fn.__name__
    prompt = (f'Problem: {description} Use only the Python standard library. Input rows is already defined; '
              'return only the code fragment assigning result, not a function.\nSetup code:\n'
              '# rows is a list, possibly empty\n# SOLUTION START\nresult = ...  # put solution in this variable')
    body = getsource(fn).split('\n', 1)[1]
    solution = dedent(body).replace('return ', 'result = ')
    tests = [f'scope = {{"rows": {rows!r}}}\nexec(CANDIDATE, scope)\nassert scope["result"] == {fn(rows)!r}'
             for rows in inputs]
    return _task(name, 'data_science', prompt, solution, tests, candidate_as_text=True, module_compile=True)


def _literal(fn, x, inverse=False):
    source = getsource(fn).replace('def ' + fn.__name__, 'def f', 1).strip()
    y = fn(deepcopy(x))
    if inverse:
        label, value = 'ARGS', x
        prompt = (f'Find arguments for which the function below returns {y!r}. f takes 1 argument(s) in this call. '
                  'Do not repeat or rewrite f. Answer with a single line `ARGS = <value>`, '
                  f'where <value> is a Python {type(x).__name__} literal.')
        check = f'{source}\nassert type(value) is {type(x).__name__} and f(value) == {y!r}'
    else:
        label, value = 'ANSWER', y
        prompt = (f'Predict the exact value returned by f({x!r}) for the function below, by reasoning about the code. '
                  'Do not repeat, call or rewrite f. Answer with a single line `ANSWER = <value>`, '
                  'where <value> is a Python literal.')
        check = f'assert value == {y!r}'
    test = (f'import ast\nstmt, = ast.parse(CANDIDATE).body\nassert isinstance(stmt, ast.Assign)\n'
            f'target, = stmt.targets\nassert target.id == {label!r}\nvalue = ast.literal_eval(stmt.value)\n{check}')
    return _task(fn.__name__, 'code_reasoning', prompt + f'\n\n```python\n{source}\n```',
                 f'{label} = {value!r}', [test], candidate_as_text=True, module_compile=True)


# Algorithms: use simple exhaustive references on bounded fixtures.
def calm_span(a, k):
    return max([0] + [j-i for i in range(len(a)) for j in range(i+1, len(a)+1)
                      if max(a[i:j])-min(a[i:j]) <= k])


def patch_fee(a, fee):
    dp = [0]
    for i, cost in enumerate(a):
        dp.append(min(dp[-1]+cost, dp[max(0, i-2)]+fee))
    return dp[-1]


def parity_arc(a):
    n = len(a)
    return max([0] + [k for i in range(n) for k in range(1, n+1)
                      if all((a+a)[j] % 2 != (a+a)[j+1] % 2 for j in range(i, i+k-1))])


def exact_sums(a, goal):
    return sum(sum(a[i:j]) == goal for i in range(len(a)) for j in range(i+1, len(a)+1))


def tunnel_fee(a):
    if len(a) < 2:
        return 0
    return min(abs(a[0]-a[k])+tunnel_fee(a[k:]) for k in (1, 2) if k < len(a))


def ferry_slots(weights, cap):
    if not weights:
        return 0
    return 1 + min([ferry_slots(weights[1:], cap)] + [ferry_slots(weights[1:i]+weights[i+1:], cap)
                    for i in range(1, len(weights)) if weights[0]+weights[i] <= cap])


def shelf_gap(a, k):
    import itertools
    return max(min(y-x for x, y in zip(s, s[1:])) for s in itertools.combinations(sorted(a), k))


def shield_path(a):
    def visit(i, j, free):
        nxt = [(r,c) for r,c in ((i+1,j),(i,j+1)) if r < len(a) and c < len(a[0])]
        best = a[i][j] + min((visit(r,c,free) for r,c in nxt), default=0)
        return min(best, min((visit(r,c,False) for r,c in nxt), default=0)) if free else best
    return visit(0,0,True)


def cut_balance(a):
    return min(range(1, len(a)), key=lambda i: abs(sum(a[:i])-sum(a[i:])))


def tide_start(a):
    for i in range(len(a)):
        if all(sum((a+a)[i:j]) >= 0 for j in range(i+1, i+len(a)+1)):
            return i
    return -1


# Function writing and debugging.
def escape_marks(s):
    out, quoted = '', False
    for c in s:
        if quoted or c != '~':
            out += c
            quoted = False
        else:
            quoted = True
    return out + ('~' if quoted else '')


def latest_alive(events):
    d = {}
    for name, active in events:
        d.pop(name, None)
        if active:
            d[name] = None
    return list(d)


def bucket_labels(a, width):
    return [(x//width*width, (x//width+1)*width) for x in a]


def case_blocks(s):
    return [i for i, c in enumerate(s) if c.isupper() and (not i or not s[i-1].isupper())]


def sparse_zip(a, b):
    import itertools
    return list(itertools.zip_longest(a, b, fillvalue='?'))


def odd_streaks(a):
    import itertools
    return [x for x, group in itertools.groupby(a) if len(list(group)) % 2]


def compact_paths(paths):
    return [p for p in dict.fromkeys(paths) if not any(p.startswith(q+'/') for q in paths)]


def split_quota(n, names):
    return {x: n//len(names)+(i < n%len(names)) for i, x in enumerate(names)}


def prefix_restore(items):
    result = []
    for n, suffix in items:
        result.append((result[-1][:n] if result else '') + suffix)
    return result


def stable_alias(keys):
    seen = set()
    out = []
    for k in keys:
        x, n = k, 1
        while x in seen:
            x = f'{k}:{n}'
            n += 1
        seen.add(x)
        out.append(x)
    return out


def pulse(a):
    return sum(x is not None for x in a)


def deltas(a):
    return [y-x for x,y in zip(a,a[1:])]


def cap_runs(s):
    return ''.join(c for i,c in enumerate(s) if i < 2 or s[i-2:i] != c*2)


def rank_pairs(pairs):
    return sorted(pairs, key=lambda p: (-p[1], p[0]))


def suffix_once(s, suffix):
    return s.removesuffix(suffix)


def interleave(a,b):
    return [x for i in range(max(len(a),len(b))) for seq in (a,b) for x in seq[i:i+1]]


def index_log(a):
    return {x: a.index(x) for x in a}


def blocks(n,k):
    return (n+k-1)//k


def near_repeat(a,k):
    return any(a[i] in a[i+1:i+k+1] for i in range(len(a)))


def stop_at(a, marker):
    return a[:a.index(marker)] if marker in a else a[:]


# Standard-library data transformations, not DS-1000.
def carry(rows):
    seen, out = {}, []
    for key, x in rows:
        if x is not None:
            seen[key] = x
        out.append(seen.get(key))
    return out


def dense(rows):
    order = sorted(set(rows), reverse=True)
    return [order.index(x)+1 for x in rows]


def lower_median(rows):
    groups = {}
    for k,v in rows:
        groups.setdefault(k, []).append(v)
    return {k:sorted(v)[(len(v)-1)//2] for k,v in groups.items()}


def weighted(rows):
    w = sum(b for a,b in rows if a is not None)
    return sum(a*b for a,b in rows if a is not None)/w if w else None


def rolling(rows):
    out = []
    for i in range(len(rows)):
        window = [x for x in rows[max(0,i-2):i+1] if x is not None]
        out.append(sum(window) if len(window)>=2 else None)
    return out


def transitions(rows):
    d = {}
    for pair in zip(rows, rows[1:]):
        if pair[0] != pair[1]:
            d[pair] = d.get(pair,0)+1
    return d


def pivot(rows):
    d = {}
    for r,c,v in rows:
        inner = d.setdefault(r,{})
        inner[c] = inner.get(c,0)+v
    return d


def first_cross(rows):
    sums, out = {}, {}
    for i,(k,v) in enumerate(rows):
        sums[k] = sums.get(k,0)+v
        if sums[k]>=5:
            out.setdefault(k,i)
    return out


def baseline(rows):
    start, out = {}, []
    for k,v in rows:
        out.append(None if v is None else v-start.setdefault(k,v))
    return out


def sessions(rows):
    last, count = {}, {}
    for k,t in rows:
        if k not in last or t-last[k]>5:
            count[k] = count.get(k,0)+1
        last[k] = t
    return count


# Independent literal prediction and inversion problems.
def ribbon(s):
    out = ''
    for c in s:
        out = (c+out)[::-1] if c.isdigit() else out+c
    return out


def track(a):
    b = a[1:]
    a[::2] = a[::2][::-1]
    return a + b[:2]


def ledger(s):
    d = {}
    for i,c in enumerate(s):
        d[c] = i-d.get(c,0)
    return sorted(d.items())


def twist(x):
    for i in range(5):
        x = (x*3+i) % 17
    return x


def pop_walk(a):
    out = []
    while a:
        out.append(a.pop(sum(a)%len(a)))
    return out


def stripe(s):
    return s[1::2] + s[::2][::-1]


def braid(a):
    return [x-i if i%2 else x+i for i,x in enumerate(a)][::-1]


def stamp(n):
    return (n//13,n%13,n%7)


def pair_delta(a):
    return [a[0]] + [y-x for x,y in zip(a,a[1:])]


def mirror_word(s):
    return '-'.join(x[::-1] for x in s.split(':')[::-1])


def tasks():
    def algo(fn, desc, *cases):
        return _function(fn, desc, cases, algorithm=True)

    def unary(fn, desc, *inputs):
        return _function(fn, desc, [(x,) for x in inputs])

    def fix(fn, desc, bug, *cases):
        return _function(fn, desc, cases, bug=bug)

    pairs = [[], [('a',1)], [('a',5),('b',-1),('a',0),('b',8),('a',4)], [('c',2),('c',1),('c',4),('c',5)]]
    gaps = [[], [('a',None),('b',0),('a',4),('a',None),('b',-1)], [('x',0),('x',2),('x',None)], [('z',None)]]
    sample = [
        algo(calm_span, 'Longest contiguous length with max minus min at most k. Empty gives 0. k>=0.', ([1,3,6],2), ([],2), ([4,4,2,4],0), ([-2,3,-1,0,1],2), ([5,6,4,3,3,2],2)),
        algo(patch_fee, 'Cover every position once with tiles. A singleton costs a[i]; a tile of length 1 to 3 costs fee. Return minimum total. Costs nonnegative.', ([3,4],5), ([],2), ([1,8,8,8,1],6), ([0,8,0,8,0],4), ([5]*7,2)),
        algo(parity_arc, 'Longest contiguous circular arc with alternating parity. Visit each index at most once; empty gives 0.', ([2,3,2],), ([],), ([2,4,6],), ([1,2,4,3,6],), ([1,2,3,4],)),
        algo(exact_sums, 'Count nonempty contiguous subarrays with sum goal. Integers may be negative.', ([1,2,3],3), ([0]*8,0), ([],0), ([-1,1,-1,1],0), ([-3,1,-1],-3)),
        algo(tunnel_fee, 'Start at index 0; jump forward 1 or 2 indices to reach the last. Pay absolute height difference per jump. Minimum cost for nonempty heights a?', ([2,8,1],), ([9],), ([2,1,10,3,7,4],), ([-5,4,10,1],)),
        algo(ferry_slots, 'Minimum boats needed, each with at most two riders and total weight at most cap. All individual weights positive and fit.', ([1,2,2],3), ([],5), ([3,1,4,2,2],4), ([2,2,2,2],4), ([5,1,1],5)),
        algo(shelf_gap, 'Choose k distinct indices from integer positions a. Maximize and return the minimum distance between chosen positions. Duplicates possible, 2<=k<=len(a).', ([0,2,5],2), ([3,3,3],2), ([4,0,9,2,10],3), ([-8,-4,2,9],4)),
        algo(shield_path, 'Minimum sum from top left to bottom right of nonempty rectangular integer grid a, moving right or down. May zero at most one visited cell, including endpoints.', ([[1,2],[3,4]],), ([[-1]],), ([[6]],), ([[0,-3,7],[9,2,5]],), ([[8,1,-2,9]],)),
        algo(cut_balance, 'Split a into two nonempty contiguous parts minimizing absolute difference of sums. Return smallest optimal left length. Signed ints, len>=2.', ([1,2,3],), ([-1,-4,6,-3],), ([2,2,2],), ([0,0,0],), ([4,1],)),
        algo(tide_start, 'Return smallest zero-based start of a circular traversal of all net changes a such that running sum from zero never goes negative. Return -1 if impossible. Nonempty.', ([-1,2],), ([-4,1],), ([0,0],), ([2,-3,1,4,-3],), ([-1,-2,3],)),
        unary(escape_marks, 'Each ~ quotes the next character, emitting it literally instead of the pair. Keep a trailing unpaired ~.', 'a~b', '~~~', '~x~~y~', '', '~~~~!'),
        unary(latest_alive, 'Events are (name, active_bool). Return active names ordered by time of most recent activation. Repeated activation moves to end.', [('a',True)], [], [('x',True),('y',True),('x',True)], [('a',False),('y',True),('y',False)]),
        _function(bucket_labels, 'Return list of (lo,hi) bucket bounds per integer x in a, with lo<=x<hi, lo a multiple of positive width and hi=lo+width.', [([3],2), ([],5), ([-5,-4,-1,0,1,4],4), ([8,12],1)]),
        unary(case_blocks, 'Return zero-based starts of maximal runs of uppercase characters as defined by str.isupper.', 'aBC', 'A2ZxCD', '', 'ÉÀaÜ', 'aa'),
        _function(sparse_zip, 'Zip lists to length of longer as list of tuples. Missing entries use "?"; preserve explicit None.', [([1],[2,3]), ([],[]), ([None,0],[]), (['','a'],[False,None])]),
        unary(odd_streaks, 'For each maximal run of equal consecutive values of odd length, emit its value once, preserving order. Return a list.', [1,2,2], [], [1,1,1,0,0,1], ['a','a','a','b'], [0,0]),
        unary(compact_paths, 'Return unique paths in first-seen order, excluding descendants of any other supplied path. Paths are nonempty slash-separated components with no leading or trailing slash.', ['a','a/b'], ['a/b','ab','a','a'], ['d/e','d/ee','x/y/z','x/y'], []),
        _function(split_quota, 'Distribute n nonnegative units as evenly as possible among unique names in given order, earlier names taking remainder first. Return dict including zeros. Nonempty names.', [(4,['a','b']), (1,['z','a','t']), (0,['x']), (8,['x','y','z'])]),
        unary(prefix_restore, 'Decode (n,suffix) pairs to a list of words. Each is the first n characters of previous decoded word plus suffix, starting from empty.', [(0,'abc'),(1,'d')], [], [(0,'stem'),(3,'p'),(4,'s'),(0,'')], [(0,''),(0,'x')]),
        unary(stable_alias, 'For each string k emit k if not yet emitted; otherwise emit k followed by colon and smallest positive decimal integer making an unused string. Return list.', ['a','a'], ['a:1','a','a','a:1'], [], ['','','',':1']),
        fix(pulse, 'Count non-None entries.', 'return sum(bool(x) for x in a)', ([1,None],), ([0,False,None,''],), ([],), ([None,None],)),
        fix(deltas, 'List successive differences, later minus earlier.', 'return [a[i]-a[i-1] for i in range(len(a))]', ([1,4],), ([],), ([5],), ([-2,0,-8,7],)),
        fix(cap_runs, 'Shorten each consecutive character run to at most two copies.', "return ''.join(c for i,c in enumerate(s) if i<2 or s[i-2]!=c)", ('aaa',), ('ababa',), ('',), ('aaaaabbbbbba',)),
        fix(rank_pairs, 'Sort (name,score) pairs by descending score, ties ascending name.', 'return sorted(pairs, key=lambda p:p[1], reverse=True)', ([('a',1),('b',2)],), ([('z',0),('a',0)],), ([],), ([('a',-1),('b',1),('b',-2)],)),
        fix(suffix_once, 'Remove exactly one occurrence of suffix from end if present, otherwise return unchanged. Empty suffix changes nothing.', 'return s.rstrip(suffix)', ('ab','b'), ('abab','ab'), ('abc','bcx'), ('abc','')),
        fix(interleave, 'Interleave two lists starting with a and append any leftover entries.', 'return [x for pair in zip(a,b) for x in pair]', ([1],[2]), ([],[2]), ([0,1,2],[3]), ([None],[False,2])),
        fix(index_log, 'Map each string to its first zero-based index.', 'return {v:i for i,v in enumerate(a)}', (['a','b'],), (['a','b','a'],), ([],), (['z','z','z'],)),
        fix(blocks, 'Minimum number of containers of positive capacity k for n nonnegative units. Integers may be huge.', 'return n//k + 1', (5,2), (0,1), (12,4), (10**24+1,10**12)),
        fix(near_repeat, 'True iff equal values occur at two distinct positions at distance at most k. k>=0.', 'return any(x in a[i+1:i+k] for i,x in enumerate(a))', ([1,1],2), ([1,2,1],2), ([0,0],0), ([],3), ([1,2,1],1)),
        fix(stop_at, 'Return list prefix before first marker, whole list if absent.', 'return a[:a.index(marker)]', ([1,2],2), ([],3), ([1,2],9), ([0,0,1],0)),
        _fragment(carry, 'For (key,value) pairs forward-fill None within each key only, leaving leading missing values None. Return list of values in row order.', gaps),
        _fragment(dense, 'Return list of dense descending ranks for integer observations in original order, highest rank 1, ties share rank with no gaps.', [[],[7],[2,5,2,1],[-2,-1,-1,6,6]]),
        _fragment(lower_median, 'Map each key in (key,int) rows to its lower median (smaller middle for even counts).', pairs),
        _fragment(weighted, 'Return weighted mean of (value,weight) rows ignoring None values entirely; return None for zero total weight. Weights nonnegative.', [[],[(None,1),(4,2),(1,1)],[(0,3),(4,1)],[(3,0)]]),
        _fragment(rolling, 'For each position sum the last up to 3 positions including current, skipping None. Output None if fewer than two numbers in that window. Return list.', [[],[1,None,3,None,0,2],[None],[0,-2,3,2]]),
        _fragment(transitions, 'Return dict from ordered pair of distinct adjacent labels to frequency, ignoring self transitions without deleting rows.', [[],['x'],list('aabbaabb'),list('abbaac')]),
        _fragment(pivot, 'Pivot (row,column,value) triples into nested dict, outer row, inner column. Sum duplicate cells and omit absent cells.', [[],[('a','x',1),('a','x',-1),('b','x',0)],[('a','p',3),('a','q',4)]]),
        _fragment(first_cross, 'For (key,delta) pairs map each key to first global zero-based row index where its cumulative sum reaches at least 5. Omit keys never reaching it.', pairs),
        _fragment(baseline, 'For each (key,value) pair subtract first non-None value for its key. Return list in row order preserving None.', gaps),
        _fragment(sessions, 'Map each user to session count given chronological (user,minute) rows. Start a new session at first event and after gaps strictly over 5 since that user’s last event.', [[],[('a',0),('b',1),('a',5),('b',7),('a',11)],[('x',1),('x',1),('x',7)]]),
        _literal(ribbon, 'a3cd4z6'), _literal(track, [2,9,3,4,7,5,8]), _literal(ledger, 'cabbacabc'),
        _literal(twist, 14), _literal(pop_walk, [3,7,0,2,4,5]), _literal(stripe, 'mosaic', True),
        _literal(braid, [8,1,-1,3,4], True), _literal(stamp, 391, True),
        _literal(pair_delta, [2,4,-1,0,3], True), _literal(mirror_word, 'reef:sky:otter', True),
    ]
    if len({t.task_id for t in sample}) != 50 or Counter(t.task_type for t in sample) != dict.fromkeys(TASK_TYPES, 10):
        raise ValueError('Expected 50 unique tasks, ten per category')
    return sample
