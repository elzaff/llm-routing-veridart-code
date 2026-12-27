from .week15_holdout import _fragment


def peer_means(rows):
    from collections import defaultdict

    stats = defaultdict(lambda: [0, 0])
    for group, value in rows:
        if value is not None:
            stats[group][0] += value
            stats[group][1] += 1
    out = []
    for group, value in rows:
        total, count = stats.get(group, (0, 0))
        if value is not None:
            total -= value
            count -= 1
        out.append(total / count if count else None)
    return out


def calibration_lookup(rows):
    from bisect import bisect_right
    from collections import defaultdict
    from operator import itemgetter

    updates = defaultdict(list)
    for device, time, value in rows:
        if value is not None:
            updates[device].append((time, value))
    time_of = itemgetter(0)
    for series in updates.values():
        series.sort(key=time_of)
    out = []
    for device, time, value in rows:
        if value is None:
            series = updates.get(device, ())
            pos = bisect_right(series, time, key=time_of)
            out.append(series[pos - 1][1] if pos else None)
    return out


def percentile_midpoints(rows):
    from collections import Counter

    counts = Counter(rows)
    below = 0
    rank = {}
    for value in sorted(counts):
        count = counts[value]
        rank[value] = (2 * below + count) / (2 * len(rows))
        below += count
    return [rank[value] for value in rows]


def word_pair_support(rows):
    from collections import Counter
    from itertools import combinations

    support = Counter()
    for words in rows:
        support.update(combinations(sorted(set(words)), 2))
    return dict(support)


def active_span_counts(rows):
    from collections import defaultdict

    changes = defaultdict(int)
    for start, end in rows:
        changes[start] += 1
        changes[end] -= 1
    out = []
    active = 0
    previous = None
    for time in sorted(changes):
        change = changes[time]
        if change:
            if active:
                out.append((previous, time, active))
            previous = time
            active += change
    return out


def threshold_counts(rows):
    from collections import defaultdict

    counts = defaultdict(lambda: [0, 0])
    for score, positive in rows:
        counts[score][0 if positive else 1] += 1
    out = []
    true_positives = false_positives = 0
    for score in sorted(counts, reverse=True):
        positives, negatives = counts[score]
        true_positives += positives
        false_positives += negatives
        out.append((score, true_positives, false_positives))
    return out


def cohort_retention(rows):
    from collections import defaultdict

    visits = defaultdict(set)
    for user, day in rows:
        visits[user].add(day)
    retention = defaultdict(int)
    for days in visits.values():
        first_day = min(days)
        for day in days:
            retention[first_day, day - first_day] += 1
    return dict(retention)


def fill_internal_nones(rows):
    from itertools import pairwise

    out = rows.copy()
    observed = ((i, value) for i, value in enumerate(rows) if value is not None)
    for (left, a), (right, b) in pairwise(observed):
        for i in range(left + 1, right):
            out[i] = (a * (right - i) + b * (i - left)) / (right - left)
    return out


def profile_columns(rows):
    from collections import defaultdict

    present = defaultdict(int)
    nulls = defaultdict(int)
    distinct = defaultdict(set)
    for row in rows:
        for key, value in row.items():
            present[key] += 1
            if value is None:
                nulls[key] += 1
            else:
                distinct[key].add(value)
    return {key: (len(rows) - count, nulls[key], len(distinct[key])) for key, count in present.items()}


def sparse_ragged_grid(rows):
    entries = [(i, j, value) for i, row in enumerate(rows) for j, value in enumerate(row) if value != 0]
    return len(rows), max(map(len, rows), default=0), entries


def path_rollups(rows):
    from collections import defaultdict

    totals = defaultdict(int)
    for path, amount in rows:
        for length in range(len(path) + 1):
            totals[path[:length]] += amount
    return dict(totals)


def utc_day_net(rows):
    from collections import defaultdict
    from datetime import datetime, timezone

    totals = defaultdict(int)
    for timestamp, amount in rows:
        day = datetime.fromisoformat(timestamp).astimezone(timezone.utc).date().isoformat()
        totals[day] += amount
    return dict(totals)


def quota_percentages(rows):
    total = sum(weight for _, weight in rows)
    if total:
        shares = [divmod(100 * weight, total) for _, weight in rows]
        leftover = 100 - sum(points for points, _ in shares)
        order = sorted(range(len(rows)), key=lambda i: (-shares[i][1], i))
        bumped = set(order[:leftover])
        out = [(name, shares[i][0] + (i in bumped)) for i, (name, _) in enumerate(rows)]
    else:
        out = [(name, 0) for name, _ in rows]
    return out


def matched_deltas(rows):
    from collections import defaultdict, deque

    right = defaultdict(deque)
    for key, side, value in rows:
        if side == 'R':
            right[key].append(value)
    out = []
    for key, side, value in rows:
        if side == 'L' and (matches := right.get(key)):
            out.append((key, matches.popleft() - value))
    return out


def canonical_spellings(rows):
    from collections import Counter, defaultdict

    variants = defaultdict(Counter)
    for text in rows:
        label = text.strip()
        if label:
            variants[label.casefold()][label] += 1
    return {key: min(counts, key=lambda label: (-counts[label], label)) for key, counts in variants.items()}


def pareto_measurements(rows):
    survivors = set()
    best_quality = None
    for cost, quality in sorted(set(rows), key=lambda pair: (pair[0], -pair[1])):
        if best_quality is None or quality > best_quality:
            survivors.add((cost, quality))
            best_quality = quality
    return [pair for pair in rows if pair in survivors]


def plateau_peaks(rows):
    out = []
    start = 0
    for stop in range(1, len(rows)):
        if rows[stop] != rows[start]:
            if start > 0 and rows[start - 1] < rows[start] > rows[stop]:
                out.append((start, stop, rows[start]))
            start = stop
    return out


def balanced_group_folds(rows):
    from collections import Counter

    sizes = Counter(rows)
    load = [0, 0, 0]
    fold = {}
    for group in sorted(sizes, key=lambda group: (-sizes[group], group)):
        chosen = min(range(3), key=load.__getitem__)
        fold[group] = chosen
        load[chosen] += sizes[group]
    return [fold[group] for group in rows]


def sequence_gaps(rows):
    from collections import defaultdict
    from itertools import pairwise

    ids = defaultdict(set)
    for feed, number in rows:
        ids[feed].add(number)
    out = {}
    for feed, numbers in ids.items():
        gaps = [(a + 1, b - 1) for a, b in pairwise(sorted(numbers)) if b > a + 1]
        if gaps:
            out[feed] = gaps
    return out


def pooled_sample_variance(rows):
    from collections import defaultdict

    moments = defaultdict(lambda: [0, 0, 0])
    for group, n, total, squares in rows:
        state = moments[group]
        state[0] += n
        state[1] += total
        state[2] += squares
    return {group: (n, (n * squares - total * total) / (n * (n - 1)) if n >= 2 else None)
            for group, (n, total, squares) in moments.items()}


def tasks():
    return [
        _fragment(peer_means,
                  'Rows are (group: str, value: int or None) tuples. Produce a list in input order, one '
                  'float or None per row: the mean of all non-None values in its group at other row indices, '
                  'or None if none remain. Equal values in different rows still contribute separately.',
                  [[], [('a', 9)], [('a', None), ('b', None), ('a', 0)],
                   [('a', -2), ('b', 8), ('a', 2), ('b', 8), ('a', 8), ('b', None)]]),
        _fragment(calibration_lookup,
                  'Rows are (device: str, timestamp: int, value: int or None) tuples in arbitrary order. '
                  'An integer value sets that device\'s calibration; None requests it. For each request in '
                  'input order, output the int from the set with the greatest timestamp at or before its '
                  'timestamp, or None if no set qualifies. Among tied sets for a device, the last input '
                  'occurrence wins even if after the request. The result is a list with only request results.',
                  [[], [('a', 8, 5)], [('a', 3, None), ('b', 1, 8), ('a', 4, 9)],
                   [('a', 2, None), ('a', 4, 9), ('a', 1, 6), ('b', 5, None), ('a', 2, 1),
                    ('a', 3, None), ('a', 2, 0), ('a', 5, None), ('a', 1, None)]]),
        _fragment(percentile_midpoints,
                  'Rows is a list of integers. For each value x in input order, output its midpoint '
                  'percentile as a float on the 0–1 scale: (count of rows strictly below x plus half the '
                  'count of rows equal to x) divided by the total row count. Keep one result per input row.',
                  [[], [12], [4, 4, 4], [9, -2, 9, 0], [7, 8, 6, 8, 5]]),
        _fragment(word_pair_support,
                  'Each row is a list of words (strings) in one document. Produce a dict mapping each '
                  'observed pair of distinct co-occurring words to the int number of documents containing '
                  'both. Keys are 2-tuples in Python lexicographic order. Repetition within one document '
                  'does not increase a pair count; identical documents are still separate rows.',
                  [[], [[], ['oak', 'oak'], ['ash']], [['pear', 'apple', 'pear', 'kiwi']],
                   [['b', 'a'], ['b', 'a'], ['b', 'c', 'b'], ['a', 'B', 'b'], []]]),
        _fragment(active_span_counts,
                  'Rows are integer (start, end) intervals with start <= end, counting duplicate intervals '
                  'separately. Treat them as half-open [start, end). Produce a list of int tuples '
                  '(start, end, active_count), sorted by start, for the maximal positive-length spans '
                  'where the active interval count is constant and positive. Merge adjacent spans when '
                  'their counts agree; omit gaps and zero-length intervals.',
                  [[], [(2, 2), (-3, -3)], [(2, 4), (0, 2), (4, 5), (6, 7)],
                   [(2, 5), (-1, 3), (0, 2), (2, 5), (1, 1)]]),
        _fragment(threshold_counts,
                  'Rows are (score: int, is_actual_positive: bool) tuples. At each distinct score, use it '
                  'as a threshold and predict positive for all rows with score >= threshold. Produce a list '
                  'of (threshold, true_positive_count, false_positive_count) int tuples in descending '
                  'threshold order. Count duplicate rows and emit tied scores only once.',
                  [[], [(5, False)], [(2, False), (2, True), (2, True)],
                   [(0, True), (5, False), (-1, False), (5, True), (2, False), (0, True)]]),
        _fragment(cohort_retention,
                  'Rows are (user: str, day: int) visits in arbitrary order. A user\'s cohort day is their '
                  'minimum visit day. Produce a dict from (cohort_day: int, offset: int) tuples to int '
                  'counts of distinct users of that cohort visiting on cohort_day + offset. Include offset '
                  'zero, count repeat visits on the same day once per user, and omit unobserved offsets.',
                  [[], [('u', -3)], [('u', 8), ('u', 3), ('u', 8), ('u', 3)],
                   [('b', 7), ('a', 4), ('a', 2), ('c', 7), ('b', 2), ('b', 4), ('c', 8), ('a', 4)]]),
        _fragment(fill_internal_nones,
                  'Rows is a list of integers and None. Produce a list of the same length. Leave each '
                  'integer and any unbounded None unchanged. For a None at index i strictly between its '
                  'nearest integer neighbors a at index L and b at index R, use the float '
                  '(a*(R-i) + b*(i-L))/(R-L). Do not change rows.',
                  [[], [None, None], [None, 3, None], [3, None, None, -1, 0, None, 0],
                   [None, 9, None, -2, None]]),
        _fragment(profile_columns,
                  'Each row is a dict with string column names and int or None values. For every column '
                  'present in at least one row, produce a dict entry mapping its name to a 3-tuple of '
                  'ints: number of rows lacking the key, number explicitly storing None for that key, '
                  'and number of distinct integer values observed for that key.',
                  [[], [{}, {}], [{'count': None}, {}],
                   [{'a': 0, 'b': None}, {'a': 0, 'b': 0}, {'a': -2, 'c': None}, {'b': None}, {}]]),
        _fragment(sparse_ragged_grid,
                  'Rows is a possibly ragged list of lists of ints, including empty inner lists. Produce '
                  'a 3-tuple (height: int, width: int, entries: list). Height is the number of rows and '
                  'width is the longest row length, or zero with no rows. Entries are (row_index, '
                  'column_index, value) int tuples for nonzero cells only, using zero-based indices in '
                  'row-major order. Do not pad or change the input.',
                  [[], [[], []], [[0, 0, 0], [], [0]], [[0, -1], [8], [], [0, 0, 7, 0]]]),
        _fragment(path_rollups,
                  'Rows are (path: tuple of strings, amount: int) pairs. Produce a dict mapping each '
                  'observed path prefix to the int sum of amounts from paths with that prefix. A path '
                  'contributes to itself, its proper prefixes, and the empty tuple for the root. An empty '
                  'path contributes only to the root. Count repeat rows and keep observed prefixes whose sum is zero.',
                  [[], [((), 5), ((), -5)], [(('s', 'x'), 5), (('s', 'x'), -5)],
                   [(('a', 'b', 'c'), 4), (('a',), -2), (('z',), 3), (('a', 'q'), 6), ((), 5)]]),
        _fragment(utc_day_net,
                  'Rows are (timestamp: str, amount: int) tuples. Timestamps are valid ISO 8601 '
                  'date-times with seconds and an explicit UTC offset ±HH:MM or suffix Z. Produce a dict '
                  'from UTC calendar dates as YYYY-MM-DD strings to int sums. Convert each timestamp to '
                  'UTC before taking its date. Include days with a zero total.',
                  [[], [('2025-05-01T00:00:00Z', 0)],
                   [('2025-01-01T00:30:00+01:00', 4), ('2024-12-31T23:45:00Z', -4)],
                   [('2024-02-29T23:30:00-02:00', 7), ('2024-03-01T00:30:00+02:00', 8),
                    ('2024-02-29T12:00:00+00:00', 1), ('2024-03-01T02:00:00+00:30', -3)]]),
        _fragment(quota_percentages,
                  'Rows are (name: str, weight: nonnegative int) tuples with unique names. Produce a '
                  'list of (name, whole_percent: int) tuples in input order. If total weight is zero, '
                  'all percentages are zero. Otherwise give each row the floor of 100*weight/total '
                  'first. Distribute the points needed to reach 100, one per row, in descending order '
                  'of the discarded fraction, breaking ties by earlier input position.',
                  [[], [('zero', 0), ('empty', 0)], [('c', 1), ('b', 1), ('a', 1)],
                   [('p', 3), ('q', 1), ('zero', 0)], [('b', 2), ('c', 5), ('a', 2), ('d', 2)]]),
        _fragment(matched_deltas,
                  'Rows are (key: str, side: "L" or "R", value: int) tuples. Within each key, pair '
                  'its kth L occurrence with its kth R occurrence for each k, regardless of which comes '
                  'first. Produce a list of (key: str, R value minus L value: int) tuples for matched '
                  'pairs, ordered by the original input positions of their L rows. Ignore unmatched rows.',
                  [[], [('a', 'L', 1), ('b', 'R', 1)], [('x', 'R', 0), ('x', 'L', 7)],
                   [('a', 'R', 8), ('b', 'L', 6), ('a', 'L', 2), ('a', 'L', 2), ('b', 'R', 4),
                    ('a', 'R', 15), ('a', 'L', 100), ('b', 'R', 9)]]),
        _fragment(canonical_spellings,
                  'Rows is a list of strings. Strip leading and trailing whitespace and discard empty '
                  'strings after stripping. Group the rest by str.casefold() of their stripped value. '
                  'Produce a dict from case-folded keys to the most frequent exact stripped spelling in '
                  'that group, breaking count ties by the Python lexicographically smallest spelling.',
                  [[], [' ', '\t'], [' z ', ' Z', 'y ', ' Y', 'Y'],
                   [' a ', ' A', 'a', 'Straße', ' STRASSE ', 'straße', '\n', 'Straße ']]),
        _fragment(pareto_measurements,
                  'Rows are (cost: int, quality: int) tuples. Produce a list of the undominated input '
                  'tuples in input order. A tuple is dominated if some row has cost <= its cost and '
                  'quality >= its quality, with at least one strict inequality. Keep all copies of '
                  'an undominated tuple, since equality on both coordinates does not dominate.',
                  [[], [(2, -4), (2, -4)], [(3, 4), (1, 2), (2, 3)],
                   [(2, 2), (5, 3), (1, 1), (2, 3), (2, 3), (0, -2), (6, -5)]]),
        _fragment(plateau_peaks,
                  'Rows is a list of integers. A plateau is a maximal consecutive run of one value, '
                  'including single-element runs. Produce a list of (start_index, exclusive_stop_index, '
                  'value) int tuples for plateaus strictly higher than both immediately adjacent '
                  'values. Omit plateaus touching either end. Use zero-based indices and input order.',
                  [[], [2, 2, 2], [5, 1, 5], [0, 2, 2, 1, 3, 2, 4, 4], [-4, -1, -2, -1, -1, -4]]),
        _fragment(balanced_group_folds,
                  'Rows is a list of string group names, one per observation. Assign each whole group '
                  'to one of three folds numbered 0, 1, 2. Process groups from largest row count to '
                  'smallest, breaking size ties by Python lexicographic group name. For each group, '
                  'pick the fold with the fewest already assigned rows, breaking ties by smaller fold '
                  'number. Produce a list of int fold numbers in input row order.',
                  [[], ['x', 'x'], ['z', 'a', 'b', 'c'],
                   ['d', 'b', 'c', 'a', 'x', 'e', 'y', 'b', 'd', 'a', 'b', 'z', 'b', 'a', 'b']]),
        _fragment(sequence_gaps,
                  'Rows are (feed: str, sequence_number: int) tuples in arbitrary order. For each feed, '
                  'find missing integers strictly between its smallest and largest observed numbers, '
                  'ignoring repeated observations. Produce a dict from feed names to lists of '
                  '(first_missing, last_missing) inclusive int tuples for maximal contiguous missing '
                  'ranges in ascending order. Omit feeds with no missing numbers.',
                  [[], [('a', 1), ('a', 1), ('b', 9)], [('a', 0), ('a', -2), ('a', -1)],
                   [('a', 9), ('a', -3), ('b', 1_000_000), ('a', 1), ('b', 1), ('a', 0), ('a', 9)]]),
        _fragment(pooled_sample_variance,
                  'Rows are (group: str, n: int, total: int, squares: int) tuples representing batches '
                  'of integer observations: n is batch size, total is their sum, and squares is their sum '
                  'of squares. Add each quantity across batches within its group. Produce a dict from '
                  'each group to (pooled_count: int, sample_variance: float or None). With pooled '
                  'quantities N, S and Q, variance is (N*Q - S*S)/(N*(N-1)) when N >= 2, else None. '
                  'Keep groups represented only by empty batches, which have n = total = squares = 0.',
                  [[], [('empty', 0, 0, 0), ('one', 1, -3, 9)], [('a', 2, 8, 32), ('a', 0, 0, 0)],
                   [('a', 2, 0, 2), ('b', 1, 10, 100), ('a', 1, 0, 0), ('b', 1, 11, 121)]]),
    ]
