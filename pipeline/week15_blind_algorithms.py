from textwrap import dedent

from .schema import Task
from .week15_holdout import _function


def peak_batch_bytes(sizes, batch_limit):
    if not sizes:
        return 0
    low, high = max(sizes), sum(sizes)
    while low < high:
        cap = (low + high) // 2
        batches, used = 1, 0
        for size in sizes:
            if used + size > cap:
                batches, used = batches + 1, 0
            used += size
        if batches <= batch_limit:
            high = cap
        else:
            low = cap + 1
    return low


def cheapest_shipment_with_credit(legs, origin, destination):
    from collections import defaultdict
    from heapq import heappop, heappush

    outgoing = defaultdict(list)
    for start, end, cost in legs:
        outgoing[start].append((end, cost))
    pending = [(0, origin, False)]
    best = {(origin, False): 0}
    while pending:
        total, here, spent = heappop(pending)
        if total != best[here, spent]:
            continue
        if here == destination:
            return total
        for there, price in outgoing[here]:
            paid = total + price
            if (there, spent) not in best or paid < best[there, spent]:
                best[there, spent] = paid
                heappush(pending, (paid, there, spent))
            if not spent and ((there, True) not in best or total < best[there, True]):
                best[there, True] = total
                heappush(pending, (total, there, True))
    return None


def ordered_build_steps(steps, dependencies):
    from heapq import heapify, heappop, heappush

    successors = {step: set() for step in steps}
    remaining = dict.fromkeys(steps, 0)
    for before, after in dependencies:
        if after not in successors[before]:
            successors[before].add(after)
            remaining[after] += 1
    ready = [step for step in steps if remaining[step] == 0]
    heapify(ready)
    order = []
    while ready:
        step = heappop(ready)
        order.append(step)
        for after in successors[step]:
            remaining[after] -= 1
            if remaining[after] == 0:
                heappush(ready, after)
    return order if len(order) == len(steps) else None


def painted_lane_lengths(stripes):
    from heapq import heappop, heappush
    from itertools import pairwise

    starts = sorted((left, right, i) for i, (left, right, _) in enumerate(stripes) if left < right)
    points = sorted({point for left, right, _ in starts for point in (left, right)})
    active = []
    lengths = {}
    cursor = 0
    for left, right in pairwise(points):
        while cursor < len(starts) and starts[cursor][0] == left:
            _, end, order = starts[cursor]
            heappush(active, (-order, end))
            cursor += 1
        while active and active[0][1] <= left:
            heappop(active)
        if active:
            color = stripes[-active[0][0]][2]
            lengths[color] = lengths.get(color, 0) + right - left
    return lengths


def count_check_windows(checks, distinct, max_failures):
    if distinct == 0:
        return 0

    def at_most(limit):
        services = {}
        left = failures = count = 0
        for right, (service, failed) in enumerate(checks):
            services[service] = services.get(service, 0) + 1
            failures += failed
            while len(services) > limit or failures > max_failures:
                removed, removed_failure = checks[left]
                services[removed] -= 1
                if services[removed] == 0:
                    del services[removed]
                failures -= removed_failure
                left += 1
            count += right - left + 1
        return count

    return at_most(distinct) - at_most(distinct - 1)


def shortest_dashboard_playlist(first, second):
    from itertools import islice

    m, n = len(first), len(second)
    length = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        length[i][n] = m - i
    for j in range(n):
        length[m][j] = n - j
    for i in range(m - 1, -1, -1):
        for j in range(n - 1, -1, -1):
            if first[i] == second[j]:
                length[i][j] = 1 + length[i + 1][j + 1]
            else:
                length[i][j] = 1 + min(length[i + 1][j], length[i][j + 1])

    result = []
    i = j = 0
    while i < m and j < n:
        if first[i] == second[j]:
            result.append(first[i])
            i += 1
            j += 1
        elif (length[i + 1][j], first[i]) < (length[i][j + 1], second[j]):
            result.append(first[i])
            i += 1
        else:
            result.append(second[j])
            j += 1
    result.extend(islice(first, i, None))
    result.extend(islice(second, j, None))
    return result


def scan_zone_counts(activations):
    parent = {}
    size = {}

    def root(cell):
        while parent[cell] != cell:
            parent[cell] = parent[parent[cell]]
            cell = parent[cell]
        return cell

    zones = 0
    counts = []
    for row, col in activations:
        cell = (row, col)
        if cell not in parent:
            parent[cell] = cell
            size[cell] = 1
            zones += 1
            for neighbor in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                if neighbor not in parent:
                    continue
                a, b = root(cell), root(neighbor)
                if a != b:
                    if size[a] < size[b]:
                        a, b = b, a
                    parent[b] = a
                    size[a] += size.pop(b)
                    zones -= 1
        counts.append(zones)
    return counts


def shortest_credit_window(changes, target):
    from collections import deque

    prefixes = deque([(0, 0)])
    balance = 0
    best_length = len(changes) + 1
    best = None
    for end, change in enumerate(changes, 1):
        balance += change
        while prefixes and balance - prefixes[0][1] >= target:
            start, _ = prefixes.popleft()
            if end - start < best_length:
                best_length = end - start
                best = (start, end)
        while prefixes and prefixes[-1][1] >= balance:
            prefixes.pop()
        prefixes.append((end, balance))
    return best


def shared_loading_slots(first, second):
    slots = []
    i = j = 0
    while i < len(first) and j < len(second):
        a, b = first[i]
        c, d = second[j]
        start, end = max(a, c), min(b, d)
        if start < end:
            slots.append((start, end))
        if b <= d:
            i += 1
        else:
            j += 1
    return slots


def merge_telemetry_feeds(feeds):
    from heapq import merge

    return list(merge(*feeds, key=lambda event: event[0]))


def max_manifest_priority(packages, capacity):
    best = [0] * (capacity + 1)
    for weight, priority in packages:
        for limit in range(capacity, weight - 1, -1):
            best[limit] = max(best[limit], best[limit - weight] + priority)
    return best[capacity]


def split_escaped_labels(text):
    fields = []
    field = []
    escaped = False
    for char in text:
        if escaped:
            field.append(char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == ",":
            fields.append("".join(field))
            field.clear()
        else:
            field.append(char)
    fields.append("".join(field))
    return fields


def tasks() -> list[Task]:
    return [
        _function(
            peak_batch_bytes,
            "Files must be uploaded in their listed order. Partition `sizes`, a list of up to 1000 nonnegative "
            "integer byte counts, into at most `batch_limit` nonempty contiguous batches (a positive integer). "
            "Every file belongs to exactly one batch. Return the smallest possible value of the largest batch "
            "sum, or 0 if there are no files.",
            [
                ([4, 2, 7, 3, 5], 3),
                ([], 3),
                ([0, 0], 1),
                ([7, 1, 2], 5),
                ([3, 1, 4], 1),
                ([5, 5, 5, 5, 5], 2),
                ([1, 8, 1, 8, 1], 3),
                ([2, 3, 1, 2, 4, 3], 3),
            ],
            algorithm=True,
        ),
        _function(
            cheapest_shipment_with_credit,
            "Find the minimum cost to ship from `origin` to `destination`. `legs` contains up to 200 directed "
            "(start, end, cost) tuples, with string terminal names and nonnegative integer costs. Parallel legs "
            "are allowed. A credit may make any one leg of your route free; it need not be used. Return the "
            "minimum total cost as an integer, 0 if origin equals destination, or None if no route exists.",
            [
                ([("D", "A", 4), ("A", "S", 9), ("D", "B", 6), ("B", "S", 7)], "D", "S"),
                ([], "D", "D"),
                ([("S", "D", 10)], "D", "S"),
                ([("D", "H", 9), ("D", "H", 3), ("H", "S", 7)], "D", "S"),
                ([("D", "A", 15), ("A", "S", 8), ("D", "B", 4), ("B", "C", 50), ("C", "S", 1)], "D", "S"),
                ([("D", "H", 1), ("H", "S", 100), ("D", "X", 20), ("X", "H", 0)], "D", "S"),
                ([("D", "H", 0), ("H", "D", 0), ("H", "S", 0)], "D", "S"),
            ],
            algorithm=True,
        ),
        _function(
            ordered_build_steps,
            "Return the lexicographically smallest build order as a list, using ordinary Python string order. "
            "`steps` contains up to 250 distinct names. Each of up to 1000 dependency pairs (before, after) "
            "names two listed steps and requires `before` to run before `after`. Pairs can repeat, and a step "
            "can depend on itself. Include every step exactly once or return None if this is impossible.",
            [
                (["pack", "lint", "test", "compile"], [("compile", "test"), ("test", "pack")]),
                ([], []),
                (["ship", "audit", "build"], []),
                (["z", "a", "b"], [("b", "z"), ("b", "z"), ("b", "a")]),
                (["check"], [("check", "check")]),
                (["free", "a", "b"], [("a", "b"), ("b", "a")]),
                (["a", "b", "c", "d"], [("c", "a"), ("b", "d"), ("d", "a")]),
            ],
            algorithm=True,
        ),
        _function(
            painted_lane_lengths,
            "`stripes` lists up to 1000 paint operations (left, right, color) in application order. "
            "Each operation paints the half-open segment [left, right); it replaces any earlier paint there. "
            "Endpoints are integers between -10**9 and 10**9, with left <= right, and colors are strings. "
            "Return a dictionary from each visible color to its total final length. Omit uncovered space "
            "and colors with zero visible length.",
            [
                ([(0, 8, "blue"), (2, 5, "red"), (4, 7, "green")],),
                ([],),
                ([(0, 3, "a"), (0, 3, "b"), (1, 1, "a")],),
                ([(-4, -2, "a"), (1, 5, "a"), (-2, 1, "b")],),
                ([(0, 10, "a"), (2, 8, "b"), (3, 4, "a"), (5, 7, "c")],),
                ([(1, 4, "same"), (3, 6, "same"), (8, 9, "same")],),
                ([(2, 2, "ignored")],),
                ([(0, 2, "a"), (2, 4, "b"), (2, 3, "a")],),
            ],
            algorithm=True,
        ),
        _function(
            count_check_windows,
            "Count nonempty contiguous windows in `checks`, a list of up to 2000 (service, failed) tuples. "
            "Service names are strings, and `failed` is a bool. A window qualifies if it includes exactly "
            "`distinct` different service names and at most `max_failures` entries with failed=True. "
            "Both limits are nonnegative integers. Count windows by index range, even if contents repeat.",
            [
                ([("api", False), ("db", True), ("api", False), ("api", True)], 2, 1),
                ([], 1, 0),
                ([("api", False), ("api", False)], 0, 0),
                ([("api", True), ("api", False), ("api", False), ("api", True)], 1, 0),
                ([("a", False), ("b", False), ("c", False), ("a", False)], 2, 8),
                ([("a", True), ("b", True)], 2, 1),
                ([("a", False), ("a", True), ("b", False), ("b", False)], 2, 1),
                ([("a", False), ("b", False)], 3, 2),
            ],
            algorithm=True,
        ),
        _function(
            shortest_dashboard_playlist,
            "Two teams supply dashboard playlists `first` and `second`, each a list of at most 80 widget IDs "
            "(strings, possibly repeated). Return a merged playlist containing both input lists as "
            "subsequences: each team's IDs must appear in their original order at strictly increasing indices. "
            "An occurrence may serve both teams. Minimize the merged list length, breaking ties by ordinary "
            "Python lexicographic list order.",
            [
                (["hero", "stats"], ["feed", "stats"]),
                ([], ["x", "x"]),
                (["c", "a"], ["a", "c"]),
                (["a", "b", "a"], ["b", "a", "b"]),
                (["x", "y", "x"], ["x", "x"]),
                (["z", "a"], ["b", "z"]),
                (["b", "d"], ["a", "c"]),
                ([], []),
            ],
            algorithm=True,
        ),
        _function(
            scan_zone_counts,
            "A warehouse map starts with no scanned cells. Each entry in `activations` marks one (row, col) "
            "cell as scanned. Scanned cells sharing an edge belong to the same zone; diagonal contact alone "
            "does not connect them. A cell stays scanned, and repeat activations have no effect. Return a list "
            "of the number of connected zones after each activation. There are at most 2000 activations with "
            "integer coordinates between -10000 and 10000.",
            [
                ([(0, 0), (0, 2), (0, 1), (2, 2), (1, 2)],),
                ([],),
                ([(0, 0), (0, 0)],),
                ([(0, 0), (1, 1), (1, 0), (0, 1)],),
                ([(0, 1), (1, 0), (1, 2), (2, 1), (1, 1)],),
                ([(0, 10000), (-1, 0), (0, 0), (10000, 10000)],),
                ([(0, 1), (0, 3), (0, 1), (0, 2), (0, 4), (0, 0)],),
            ],
            algorithm=True,
        ),
        _function(
            shortest_credit_window,
            "`changes` contains up to 2000 signed integer adjustments to an account. Find the shortest "
            "nonempty contiguous slice whose sum is at least `target` (a positive integer). Return its "
            "zero-based (start, end) index tuple, with end exclusive. Break length ties by the smallest "
            "start index. Return None if no slice qualifies.",
            [
                ([2, -1, 2, 4, -2], 5),
                ([], 1),
                ([-2, -1, 0], 1),
                ([3, -9, 5, 5], 5),
                ([1, 2, -7, 1, 2], 3),
                ([-4, 4, -1, 4], 7),
                ([1, 1, 1], 3),
                ([4, -4, 2, 2], 4),
            ],
            algorithm=True,
        ),
        _function(
            shared_loading_slots,
            "Each team supplies a list of up to 100 half-open availability intervals (start, end). "
            "Endpoints are integer minutes with start < end. Each list is sorted by start and is internally "
            "nonoverlapping, though consecutive intervals may touch. Return the positive-length intersections "
            "of interval pairs as a list of tuples sorted by start. Keep adjacent intersections separate.",
            [
                ([(0, 4), (6, 9)], [(2, 5), (8, 10)]),
                ([(0, 10)], [(1, 3), (4, 5), (7, 11)]),
                ([(1, 3), (4, 5), (7, 11)], [(0, 10)]),
                ([(0, 3), (3, 5)], [(1, 3), (3, 6)]),
                ([(0, 2), (5, 7)], [(2, 5)]),
                ([], [(0, 5)]),
                ([(0, 2), (2, 4)], [(-1, 5)]),
            ],
            bug=dedent("""
                slots = []
                i = j = 0
                while i < len(first) and j < len(second):
                    a, b = first[i]
                    c, d = second[j]
                    start, end = max(a, c), min(b, d)
                    if start < end:
                        slots.append((start, end))
                    if a <= c:
                        i += 1
                    else:
                        j += 1
                return slots
            """).strip(),
        ),
        _function(
            merge_telemetry_feeds,
            "`feeds` is a list of at most 20 event lists with at most 300 events in total. Each event is an "
            "(integer_timestamp, string_payload) tuple. Each feed is sorted by nondecreasing timestamp. "
            "Return all events as one list in nondecreasing timestamp order. At a shared timestamp, lower "
            "input feed indices come first, and events within any one feed keep their original order. "
            "Do not discard duplicate events.",
            [
                ([[(1, "start"), (3, "finish")], [(2, "heartbeat")]],),
                ([],),
                ([[], [(1, "z"), (1, "a")], []],),
                ([[(2, "z"), (2, "b")], [(2, "a")]],),
                ([[(0, "same"), (1, "z")], [(0, "same"), (1, "a")]],),
                ([[(3, "a")], [], [(1, "b"), (3, "b")], [(2, "c")]],),
                ([[], []],),
            ],
            bug=dedent("""
                from heapq import merge

                return list(merge(*feeds))
            """).strip(),
        ),
        _function(
            max_manifest_priority,
            "Each entry in `packages` is a (weight, priority) tuple for one package. Positive integer weights "
            "consume cargo capacity, and nonnegative integer priorities add up across selected packages. "
            "Select each package at most once; identical entries still represent separate packages. Return "
            "the maximum total priority attainable at total weight no greater than `capacity`. There are at "
            "most 100 packages, and capacity is an integer between 0 and 1000.",
            [
                ([(2, 4), (3, 5)], 5),
                ([(2, 9)], 4),
                ([(3, 5), (3, 5)], 8),
                ([(5, 10), (3, 7), (2, 6)], 5),
                ([(1, 7), (2, 6)], 0),
                ([], 10),
                ([(8, 99), (3, 0)], 3),
            ],
            bug=dedent("""
                best = [0] * (capacity + 1)
                for weight, priority in packages:
                    for limit in range(weight, capacity + 1):
                        best[limit] = max(best[limit], best[limit - weight] + priority)
                return best[capacity]
            """).strip(),
        ),
        _function(
            split_escaped_labels,
            r"Split `text` on unescaped commas and return the decoded fields as a list of strings. "
            r"`\,` encodes a literal comma and `\\` encodes a single literal backslash. Scan escapes from "
            r"left to right; no other escape sequences or dangling backslashes occur. Keep all empty fields, "
            r"including leading and trailing ones, and preserve whitespace. The empty string has one empty "
            r"field. The input contains at most 1000 characters.",
            [
                (r"north\,west,south",),
                (r"west\\,east",),
                (r"\\\\",),
                (",,",),
                (r"\,,\,,",),
                ("",),
                (r"aisle\\north, dept\,2 ,tail\\",),
                (r"\\\,",),
            ],
            bug=dedent(r"""
                fields = []
                field = []
                escaped = False
                for char in text:
                    if char == "\\":
                        escaped = True
                    elif escaped:
                        field.append(char)
                        escaped = False
                    elif char == ",":
                        fields.append("".join(field))
                        field.clear()
                    else:
                        field.append(char)
                fields.append("".join(field))
                return fields
            """).strip(),
        ),
    ]
