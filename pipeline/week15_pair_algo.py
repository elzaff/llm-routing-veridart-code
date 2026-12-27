"""Original algorithm tasks with one public example and five private cases each."""

from .week15_holdout import _function


def switchyard_hops(n, tracks, start, finish):
    from collections import deque

    outgoing = [[] for _ in range(n)]
    for u, v, color in tracks:
        outgoing[u].append((v, color))
    queue = deque([(start, 0, 0), (start, 1, 0)])
    seen = {(start, 0), (start, 1)}
    while queue:
        u, required, hops = queue.popleft()
        if u == finish:
            return hops
        for v, color in outgoing[u]:
            state = (v, 1 - color)
            if color == required and state not in seen:
                seen.add(state)
                queue.append((v, 1 - color, hops + 1))
    return -1


def outage_pairs(n, links, removals):
    parent = list(range(n))
    size = [1] * n

    def root(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def join(u, v):
        u, v = root(u), root(v)
        if u == v:
            return 0
        if size[u] < size[v]:
            u, v = v, u
        gain = size[u] * size[v]
        parent[v] = u
        size[u] += size[v]
        return gain

    removed = set(removals)
    pairs = sum(join(u, v) for i, (u, v) in enumerate(links) if i not in removed)
    answer = [0] * len(removals)
    for i in range(len(removals) - 1, -1, -1):
        answer[i] = pairs
        pairs += join(*links[removals[i]])
    return answer


def canal_arrival(n, routes, launch, destination, ready):
    from heapq import heappop, heappush

    outgoing = [[] for _ in range(n)]
    for u, v, period, phase, duration in routes:
        outgoing[u].append((v, period, phase, duration))
    best = [float('inf')] * n
    best[launch] = ready
    queue = [(ready, launch)]
    while queue:
        time, u = heappop(queue)
        if time != best[u]:
            continue
        if u == destination:
            return time
        for v, period, phase, duration in outgoing[u]:
            arrival = time + (phase - time) % period + duration
            if arrival < best[v]:
                best[v] = arrival
                heappush(queue, (arrival, v))
    return -1


def prerequisite_waves(n, rules):
    outgoing = [[] for _ in range(n)]
    remaining = [0] * n
    for before, after in rules:
        outgoing[before].append(after)
        remaining[after] += 1
    batch = [i for i, count in enumerate(remaining) if count == 0]
    answer = []
    completed = 0
    while batch:
        answer.append(batch)
        completed += len(batch)
        next_batch = []
        for u in batch:
            for v in outgoing[u]:
                remaining[v] -= 1
                if remaining[v] == 0:
                    next_batch.append(v)
        batch = sorted(next_batch)
    return answer if completed == n else None


def ticket_desks(arrivals, durations, turnaround):
    from heapq import heappop, heappush

    idle = list(range(len(turnaround)))
    busy = []
    answer = []
    for arrival, duration in zip(arrivals, durations):
        while busy and busy[0][0] <= arrival:
            _, desk = heappop(busy)
            heappush(idle, desk)
        if idle:
            desk = heappop(idle)
            start = arrival
        else:
            start, desk = heappop(busy)
        answer.append((desk, start))
        heappush(busy, (start + duration + turnaround[desk], desk))
    return answer


def inspection_chain(jobs, gaps):
    from heapq import heappop, heappush

    pending = [[], []]
    eligible = [0, 0]
    answer = 0
    for start, end, kind, payout in sorted(jobs):
        queue = pending[kind]
        while queue and queue[0][0] <= start:
            _, value = heappop(queue)
            eligible[kind] = max(eligible[kind], value)
        value = eligible[kind] + payout
        answer = max(answer, value)
        for next_kind in range(2):
            heappush(pending[next_kind], (end + gaps[kind][next_kind], value))
    return answer


def kiosk_peak(bookings):
    changes = {}
    for start, end, load in bookings:
        changes[start] = changes.get(start, 0) + load
        changes[end] = changes.get(end, 0) - load
    peak, first, current = 0, None, 0
    for time in sorted(changes):
        current += changes[time]
        if current > peak:
            peak, first = current, time
    return peak, first


def quota_subsets(values, k, modulus, target):
    if k > len(values):
        return 0
    ways = [[0] * modulus for _ in range(k + 1)]
    ways[0][0] = 1
    for n, value in enumerate(values, 1):
        for size in range(min(n, k), 0, -1):
            for remainder, count in enumerate(ways[size - 1]):
                ways[size][(remainder + value) % modulus] += count
    return ways[k][target % modulus]


def circuit_necklaces(inventory):
    from collections import Counter
    from math import comb, gcd

    n = sum(inventory)
    if n == 0:
        return 1
    cycles_by_rotation = Counter(gcd(n, step) for step in range(n))
    fixed = 0
    for cycles, rotations in cycles_by_rotation.items():
        cycle_size = n // cycles
        if any(amount % cycle_size for amount in inventory):
            continue
        ways, remaining = 1, cycles
        for amount in inventory:
            take = amount // cycle_size
            ways *= comb(remaining, take)
            remaining -= take
        fixed += rotations * ways
    return fixed // n


def separated_badges(length, ones, rank):
    from math import comb

    def ways(slots, count):
        return comb(slots - count + 1, count) if 2 * count <= slots + 1 else 0

    if not 0 <= rank < ways(length, ones):
        return None
    answer = []
    while length:
        first_zero = ways(length - 1, ones)
        if rank < first_zero:
            answer.append('0')
            length -= 1
        else:
            rank -= first_zero
            ones -= 1
            if length == 1:
                answer.append('1')
                break
            answer.append('10')
            length -= 2
    return ''.join(answer)


def noncrossing_transfers(values, tolerance):
    n = len(values)
    if n % 2:
        return 0
    ways = [[0] * (n + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        ways[i][i] = 1
    for length in range(2, n + 1, 2):
        for start in range(n - length + 1):
            stop = start + length
            ways[start][stop] = sum(
                ways[start + 1][mate] * ways[mate + 1][stop]
                for mate in range(start + 1, stop, 2)
                if abs(values[start] - values[mate]) <= tolerance
            )
    return ways[0][n]


def echo_seams(left, right):
    if not right:
        return []
    border = [0] * len(right)
    for i in range(1, len(right)):
        k = border[i - 1]
        while k and right[k] != right[i]:
            k = border[k - 1]
        border[i] = k + (right[k] == right[i])
    k = 0
    for char in left:
        while k and (k == len(right) or right[k] != char):
            k = border[k - 1]
        k += right[k] == char
    answer = []
    while k:
        answer.append(k)
        k = border[k - 1]
    answer.reverse()
    return answer


def spaced_subsequence(text, pattern, gap):
    if not pattern:
        return 1
    step = gap + 1
    if 1 + (len(pattern) - 1) * step > len(text):
        return 0
    targets = iter(pattern)
    first = next(targets)
    previous = [int(char == first) for char in text]
    for target in targets:
        current = [0] * len(text)
        total = 0
        for i in range(step, len(text)):
            total += previous[i - step]
            if text[i] == target:
                current[i] = total
        previous = current
    return sum(previous)


def cover_markers(text, markers):
    if not markers:
        return ''
    # ponytail: bounded text and dictionary; use Aho-Corasick for large dictionaries.
    latest = [-1] * len(markers)
    best = (len(text) + 1, 0)
    for end in range(1, len(text) + 1):
        for i, marker in enumerate(markers):
            if text.endswith(marker, 0, end):
                latest[i] = end - len(marker)
        start = min(latest)
        if start >= 0:
            best = min(best, (end - start, start))
    size, start = best
    return text[start:start + size] if size <= len(text) else ''


def overlap_cells(height, width, paints, threshold):
    diff = [[0] * (width + 1) for _ in range(height + 1)]
    for top, left, bottom, right, delta in paints:
        diff[top][left] += delta
        diff[top][right] -= delta
        diff[bottom][left] -= delta
        diff[bottom][right] += delta
    answer = 0
    for i in range(height):
        load = 0
        for j in range(width):
            if i:
                diff[i][j] += diff[i - 1][j]
            load += diff[i][j]
            answer += load >= threshold
    return answer


def bounded_inversions(values, width):
    ranks = {value: i for i, value in enumerate(sorted(set(values)), 1)}
    tree = [0] * (len(ranks) + 1)

    def change(i, delta):
        while i < len(tree):
            tree[i] += delta
            i += i & -i

    def count_at_most(i):
        total = 0
        while i:
            total += tree[i]
            i -= i & -i
        return total

    answer = 0
    for i, value in enumerate(values):
        if i > width:
            change(ranks[values[i - width - 1]], -1)
        rank = ranks[value]
        answer += min(i, width) - count_at_most(rank)
        change(rank, 1)
    return answer


def blocking_ridges(heights):
    stack = []
    answer = 0
    for height in heights:
        while stack and stack[-1] < height:
            stack.pop()
            answer += 1
        if stack:
            answer += 1
            if stack[-1] == height:
                stack.pop()
        stack.append(height)
    return answer


def canopy_routes(parents, marked, queries):
    depth = [0] * len(parents)
    counts = [int(marked[0])]
    for i in range(1, len(parents)):
        parent = parents[i]
        depth[i] = depth[parent] + 1
        counts.append(counts[parent] + marked[i])

    answer = []
    # ponytail: at most 500 ancestors per climb; use binary lifting for deeper trees.
    for u, v in queries:
        a, b = u, v
        while a != b:
            if depth[a] >= depth[b]:
                a = parents[a]
            else:
                b = parents[b]
        answer.append(counts[u] + counts[v] - 2 * counts[a] + marked[a])
    return answer


def axis_aligned_corners(points):
    from collections import defaultdict
    from itertools import combinations

    columns = defaultdict(set)
    for x, y in points:
        columns[x].add(y)
    earlier = {}
    answer = 0
    for levels in columns.values():
        for pair in combinations(sorted(levels), 2):
            count = earlier.get(pair, 0)
            answer += count
            earlier[pair] = count + 1
    return answer


def offset_cycles(mapping, queries):
    cycle_ids = [-1] * len(mapping)
    positions = [0] * len(mapping)
    cycles = []
    for start in range(len(mapping)):
        if cycle_ids[start] != -1:
            continue
        cycle = []
        u = start
        while cycle_ids[u] == -1:
            cycle_ids[u] = len(cycles)
            positions[u] = len(cycle)
            cycle.append(u)
            u = mapping[u]
        cycles.append(cycle)
    answer = []
    for u, steps in queries:
        cycle = cycles[cycle_ids[u]]
        answer.append(cycle[(positions[u] + steps) % len(cycle)])
    return answer


def tasks():
    return [
        _function(
            switchyard_hops,
            'Stations are numbered 0 through n-1. Each (u, v, color) in tracks is directed '
            'and has color 0 or 1. Return the fewest tracks from start to finish with '
            'alternating colors; either color may come first. Stations may be revisited. '
            'Return -1 if unreachable.',
            [
                (3, [(0, 1, 0), (1, 2, 1)], 0, 2),
                (4, [(0, 1, 0), (1, 2, 0), (2, 3, 1)], 0, 3),
                (4, [(0, 1, 0), (0, 2, 0), (2, 1, 0), (1, 3, 0), (2, 1, 1)], 0, 3),
                (3, [(0, 1, 0), (1, 1, 1), (1, 2, 0)], 0, 2),
                (4, [(0, 1, 1), (1, 2, 0), (3, 0, 0), (1, 3, 0)], 0, 3),
                (1, [], 0, 0),
            ],
            algorithm=True,
        ),
        _function(
            outage_pairs,
            'There are n nodes numbered 0 through n-1. Each (u, v) in links is an '
            'undirected link; parallel links are distinct. Delete the links at the distinct '
            'zero-based indices in removals, in that order. Return a list giving the number '
            'of connected unordered pairs of distinct nodes immediately after each deletion.',
            [
                (3, [(0, 1), (1, 2)], [0, 1]),
                (6, [(0, 1), (1, 2), (2, 0), (2, 3), (4, 5)], [3, 1, 0, 4]),
                (4, [(0, 1), (1, 0), (1, 2), (2, 3)], [0, 3, 1]),
                (4, [(1, 1), (1, 2), (2, 2)], [0, 2, 1]),
                (5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], [4, 2, 1, 0, 3]),
                (0, [], []),
            ],
            algorithm=True,
        ),
        _function(
            canal_arrival,
            'Ports are numbered 0 through n-1. Each directed route (u, v, period, phase, '
            'duration) leaves u at nonnegative integer times t with t % period == phase '
            'and arrives at v duration minutes later. period is positive, 0 <= phase < period, '
            'and duration is nonnegative. Starting at launch at time ready >= 0, you may '
            'wait or board immediately, including at a transfer. Return earliest arrival '
            'time at destination, or -1 if unreachable.',
            [
                (2, [(0, 1, 5, 2, 3)], 0, 1, 0),
                (4, [(0, 3, 11, 9, 2), (0, 1, 3, 1, 2), (1, 3, 4, 3, 1)], 0, 3, 1),
                (4, [(0, 1, 1, 0, 1), (1, 3, 9, 0, 1), (0, 2, 5, 3, 0),
                     (2, 1, 1, 0, 0), (2, 3, 5, 4, 2)], 0, 3, 0),
                (3, [(0, 1, 4, 2, 0), (1, 2, 3, 1, 0)], 0, 2, 10),
                (4, [(0, 2, 1, 0, 2), (2, 0, 1, 0, 2), (1, 3, 1, 0, 0)], 0, 3, 0),
                (1, [], 0, 0, 17),
            ],
            algorithm=True,
        ),
        _function(
            prerequisite_waves,
            'Tasks have IDs 0 through n-1. Each (before, after) in rules requires before '
            'to finish in an earlier round than after. In each round run every remaining '
            'task whose prerequisites were finished before that round. Return the rounds '
            'as lists of IDs sorted within each round, or None if some task can never run.',
            [
                (4, [(0, 2), (1, 2), (2, 3)]),
                (7, [(5, 4), (2, 6), (0, 5), (2, 3), (0, 1), (3, 4), (0, 1)]),
                (6, [(0, 1), (3, 4), (4, 3), (4, 5)]),
                (4, [(2, 1), (1, 0), (2, 0), (0, 3)]),
                (2, [(1, 1)]),
                (0, []),
            ],
            algorithm=True,
        ),
        _function(
            ticket_desks,
            'Customers have nonnegative integer arrivals in nondecreasing order and '
            'matching positive integer durations. Process them in input order, even when '
            'arrivals tie. Desks are numbered by index in the nonempty turnaround list '
            'of nonnegative cooldown times and are initially free. For each customer, '
            'use the desk giving the earliest start no earlier than arrival, breaking ties '
            'by smallest desk index. A desk next becomes free at start + duration + its '
            'turnaround. Return a list of (desk, start) tuples in customer order.',
            [
                ([0, 0, 1], [3, 2, 1], [0, 0]),
                ([0, 0, 0, 0, 1], [2, 3, 1, 2, 4], [1, 0]),
                ([0, 0, 10, 10, 10], [4, 1, 2, 1, 1], [2, 0, 0]),
                ([2, 3, 3, 12], [4, 1, 2, 3], [2]),
                ([0, 0, 1, 4, 4, 4], [2, 4, 1, 1, 3, 2], [2, 0]),
                ([], [], [5]),
            ],
            algorithm=True,
        ),
        _function(
            inspection_chain,
            'Each optional job is (start, end, kind, payout), with integer times start < end, '
            'kind 0 or 1, and signed integer payout. Choose a sequence of jobs, using each '
            'entry at most once. Consecutive jobs a and b must satisfy '
            'b.start >= a.end + gaps[a.kind][b.kind], where gaps is a 2-by-2 table of '
            'nonnegative integers. Return the greatest total payout; choosing none is allowed.',
            [
                ([(0, 3, 0, 4), (3, 5, 1, 8), (2, 6, 0, 10)], [[0, 0], [0, 0]]),
                ([(4, 6, 0, 8), (0, 2, 0, 10), (2, 4, 1, 6), (6, 8, 1, 11)],
                 [[0, 2], [0, 0]]),
                ([(0, 1, 1, 3), (1, 2, 1, 4), (2, 3, 0, 8), (3, 4, 1, 9)],
                 [[0, 0], [1, 2]]),
                ([(0, 4, 0, 10), (0, 1, 1, 6), (1, 2, 0, -3), (2, 4, 1, 6),
                  (4, 5, 0, 7)], [[4, 0], [0, 0]]),
                ([(-5, -2, 0, -1), (-2, 0, 1, -2)], [[0, 0], [0, 0]]),
                ([], [[0, 1], [2, 0]]),
            ],
            algorithm=True,
        ),
        _function(
            kiosk_peak,
            'Each booking (start, end, load) adds a positive integer load throughout the '
            'half-open interval [start, end), with integer start <= end. Bookings may be '
            'unsorted. Return (greatest total load, earliest integer time attaining it). '
            'Return (0, None) if no interval contributes load.',
            [
                ([(1, 4, 2), (3, 5, 6)],),
                ([(8, 10, 5), (3, 8, 5), (5, 5, 100), (-4, 0, 5)],),
                ([(4, 9, 3), (1, 10, 2), (2, 7, 4), (5, 11, 1), (7, 8, 4)],),
                ([(-3, -1, 6), (-1, 2, 6), (-9, -4, 1), (2, 4, 8)],),
                ([(6, 6, 9), (-1, -1, 2)],),
                ([],),
            ],
            algorithm=True,
        ),
        _function(
            quota_subsets,
            'Count subsets of exactly k indices in the signed integer list values whose '
            'sum is congruent to target modulo the positive integer modulus. Equal values '
            'at different indices remain distinct choices. k is nonnegative; count the '
            'empty subset once when it qualifies. Return the exact count.',
            [
                ([1, 2, 4, 5], 2, 3, 0),
                ([-8, -4, 0, 3, 3, 7], 3, 5, -1),
                ([2, 2, 2, 2, 2, 2], 4, 7, 1),
                ([4, -3, 0, 5, 5, 12, -6], 3, 1, 99),
                ([], 0, 4, -8),
                ([1, 2], 3, 3, 0),
            ],
            algorithm=True,
        ),
        _function(
            circuit_necklaces,
            'inventory lists nonnegative counts for distinct colors, with total at most 120. '
            'Count distinct circular strings using exactly those counts. Strings related by '
            'rotation are one arrangement; reflection alone does not identify them. Return '
            'the exact count, including one arrangement for an empty circle.',
            [
                ([2, 2],),
                ([3, 3, 3],),
                ([4, 0, 2],),
                ([1, 1, 1, 1],),
                ([0, 0, 5],),
                ([],),
            ],
            algorithm=True,
        ),
        _function(
            separated_badges,
            'Consider binary strings of the given length with exactly `ones` copies of 1 '
            'and no adjacent 1s. Both length and ones are nonnegative integers. '
            'Return the string at zero-based rank in lexicographic order (0 sorts before 1), '
            'or None if rank is out of range. The empty string is allowed.',
            [
                (4, 2, 1),
                (9, 3, 17),
                (70, 17, 10**12),
                (5, 4, 0),
                (6, 2, 10),
                (0, 0, 0),
            ],
            algorithm=True,
        ),
        _function(
            noncrossing_transfers,
            'Pair every index in the integer list values with exactly one other index. '
            'A pair is allowed only when its values differ by at most the nonnegative '
            'tolerance. No two pairs may cross: pairs (i, j) and (k, l), each written '
            'smaller index first, cannot satisfy i < k < j < l or k < i < l < j. '
            'Return the exact number of pairings, including one empty pairing.',
            [
                ([1, 2, 2, 1], 1),
                ([0, 4, 0, 4], 0),
                ([3, 4, 8, 9, 4, 3, 5, 6], 2),
                ([5, 5, 5, 5, 5, 5, 5, 5], 0),
                ([1, 1, 1], 1),
                ([], 0),
            ],
            algorithm=True,
        ),
        _function(
            echo_seams,
            'Return all positive lengths for which the suffix of left equals the prefix '
            'of right, in increasing order. Comparisons are case-sensitive; a full-string '
            'match counts.',
            [
                ('cabab', 'ababa'),
                ('aaaaaaaa', 'aaaaa'),
                ('abababxaba', 'abacaba'),
                ('cash::fin', 'Finnish'),
                ('ÉéÉ', 'ÉéÉ'),
                ('abc', ''),
            ],
            algorithm=True,
        ),
        _function(
            spaced_subsequence,
            'Count ways to match pattern as a case-sensitive subsequence of text, choosing '
            'at least gap unused characters between consecutive chosen indices. gap is a '
            'nonnegative integer. Different index selections count separately. The empty '
            'pattern has exactly one match.',
            [
                ('aabaa', 'aa', 1),
                ('abacabadabacaba', 'aba', 2),
                ('aaaaaaa', 'aaa', 1),
                ('aaaaaaa', 'aaa', 0),
                ('abc', 'ac', 2),
                ('', '', 5),
            ],
            algorithm=True,
        ),
        _function(
            cover_markers,
            'Return the shortest contiguous substring of text containing every marker as a '
            'literal, case-sensitive substring. Occurrences may overlap. For equally short '
            'substrings use the earliest start. Return an empty string if markers is empty '
            'or no substring works. Markers are nonempty strings; there are at most 25 and '
            'text has at most 500 characters.',
            [
                ('zzababa!', ['aba', 'bab']),
                ('cabXXyzbc_abcyz', ['abc', 'yz', 'bc']),
                ('abXcd---cdYab', ['ab', 'cd']),
                ('s::start::s!', ['::s', 's:', 'start::']),
                ('north South', ['north', 'south']),
                ('abc', []),
            ],
            algorithm=True,
        ),
        _function(
            overlap_cells,
            'An initially zero grid has nonnegative dimensions height and width. For each '
            '(top, left, bottom, right, delta) in paints, add the signed integer delta to '
            'all cells with top <= row < bottom and left <= column < right. Coordinates '
            'satisfy 0 <= top <= bottom <= height and 0 <= left <= right <= width. '
            'Empty rectangles are allowed. Count cells whose final value is at least threshold.',
            [
                (3, 4, [(0, 0, 2, 3, 2), (1, 1, 3, 4, 2)], 3),
                (4, 5, [(0, 0, 4, 5, 2), (1, 1, 3, 4, -3), (2, 3, 4, 5, 2)], 2),
                (3, 4, [(0, 0, 1, 2, -2), (2, 0, 3, 4, -1), (1, 2, 1, 4, 99)], -1),
                (1, 6, [(0, 1, 1, 5, 4), (0, 2, 1, 6, -1), (0, 5, 1, 6, 4)], 3),
                (3, 2, [], 0),
                (4, 0, [(1, 0, 3, 0, 2)], -3),
            ],
            algorithm=True,
        ),
        _function(
            bounded_inversions,
            'Count index pairs i < j in the signed integer list values with j - i <= width '
            'and values[i] strictly greater than values[j]. width is a nonnegative integer.',
            [
                ([4, 1, 3, 2], 2),
                ([8, 6, 2, 4, 4, -1, 7, 0], 3),
                ([5, 1, 1, 1, 4, 0], 1),
                ([2, 2, -1, -1, 0, -2], 10),
                ([3, 2, 1], 0),
                ([], 4),
            ],
            algorithm=True,
        ),
        _function(
            blocking_ridges,
            'Count pairs of indices i < j in the integer list heights such that every '
            'height strictly between i and j is less than both endpoint heights. '
            'Adjacent indices always count; equal heights can block the view.',
            [
                ([5, 1, 4, 2],),
                ([6, 3, 3, 2, 3, 7, 7, 1, 7],),
                ([9, 2, 5, 3, 6, 1, 8],),
                ([-2, -5, -4, -5, -1],),
                ([3, 3, 3, 3],),
                ([],),
            ],
            algorithm=True,
        ),
        _function(
            canopy_routes,
            'A nonempty rooted tree has parents[0] == -1 and 0 <= parents[i] < i for '
            'every other node i. marked[i] is a Boolean. For each query (u, v), count '
            'marked nodes on the unique simple path between the two nodes, including both '
            'endpoints and counting a shared endpoint once. Return counts in query order. '
            'There are at most 500 nodes and 1000 queries.',
            [
                ([-1, 0, 0, 1], [True, False, True, True], [(3, 2), (1, 3)]),
                ([-1, 0, 0, 1, 1, 2, 3, 3, 4], [False, True, True, False, True, False,
                  True, True, False], [(6, 7), (6, 8), (6, 5), (8, 1), (4, 4), (0, 0)]),
                ([-1, 0, 1, 2, 3, 4], [True, False, True, False, True, False],
                 [(5, 0), (1, 4), (2, 2), (1, 1)]),
                ([-1, 0, 0, 0], [False, False, False, False], [(1, 2), (0, 3)]),
                ([-1], [True], [(0, 0)]),
                ([-1, 0], [True, True], []),
            ],
            algorithm=True,
        ),
        _function(
            axis_aligned_corners,
            'Given a list of integer (x, y) points, count distinct positive-area rectangles '
            'with sides parallel to the axes and all four corners present. Duplicate input '
            'points do not create additional rectangles; extra points inside or on the '
            'edges are allowed.',
            [
                ([(0, 0), (0, 2), (1, 0), (1, 2)],),
                ([(1, -1), (1, 0), (1, 2), (0, -1), (0, 0), (0, 2),
                  (-2, -1), (-2, 0), (-2, 2), (0, 0)],),
                ([(0, 0), (0, 1), (0, 2), (2, 1), (2, 2), (2, 3),
                  (5, 0), (5, 2), (5, 3)],),
                ([(0, 1), (1, 0), (2, 1), (1, 2)],),
                ([(2, 4), (2, 4), (2, 6), (2, 8), (3, 4)],),
                ([],),
            ],
            algorithm=True,
        ),
        _function(
            offset_cycles,
            'The list mapping is a permutation of 0 through len(mapping)-1. Each query '
            '(u, steps) starts independently at index u. Apply mapping steps times when '
            'steps is positive, the inverse mapping abs(steps) times when negative, '
            'or stay at u when zero. Steps can have magnitude up to 10**18. Return the '
            'resulting indices in query order.',
            [
                ([1, 2, 0], [(0, 1), (0, -1), (1, 0)]),
                ([3, 2, 1, 5, 4, 0], [(0, 10**18), (5, -10**18), (2, -9), (4, 19)]),
                ([2, 3, 4, 0, 1], [(4, -7), (0, 6), (3, 9), (0, -10)]),
                ([0, 2, 3, 1, 4], [(1, -10**18), (3, 1), (2, 12), (0, -1), (4, 3)]),
                ([0], [(0, 0), (0, -999)]),
                ([], []),
            ],
            algorithm=True,
        ),
    ]
