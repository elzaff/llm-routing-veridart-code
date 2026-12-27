from .week15_holdout import _literal


def parcel_views(labels):
    row = [labels[0]]
    shelf = [row, row[:], row]
    shelf[0].append(labels[1])
    shelf[2] = shelf[1]
    shelf[1] += [labels[2]]
    shelf[0].extend(shelf[2])
    return tuple("".join(pocket) for pocket in shelf)


def badge_callbacks(labels):
    callbacks = []
    for i, label in enumerate(labels):
        def make(tag=label, count=i):
            return tag * (1 + i % 2) + label[count:]
        callbacks.append(make)
    return [callback() for callback in reversed(callbacks)]


def locker_overlay(layers):
    base, patch = layers
    merged = base | patch
    for key in patch:
        if key in base:
            base[key] = merged.pop(key)
            merged[key] = base[key].upper()
    return {"keys": "".join(merged), "merged": list(merged.values()), "base": list(base.values())}


def crossed_threads(labels):
    stream = iter(labels)
    pairs = zip(stream, stream)
    first = next(pairs)
    skipped = next(stream)
    return first, skipped, list(pairs), next(stream, None)


def tile_walker(grid):
    row = col = 0
    dr, dc = 0, 1
    path = []
    for _ in range(10):
        path.append(grid[row][col])
        if not (0 <= row + dr < len(grid) and 0 <= col + dc < len(grid[0])):
            dr, dc = dc, -dr
        row, col = row + dr, col + dc
    return "".join(path)


def canopy_paths(tree):
    paths = {}

    def visit(branch, trail):
        if isinstance(branch, str):
            paths.setdefault(branch, []).append(trail)
        else:
            left, right = branch
            visit(left, trail + "L")
            visit(right, trail + "R")

    visit(tree, "")
    return paths


def inspection_log(readings):
    log = []
    for text in readings:
        try:
            reading = int(text)
            if reading == 0:
                break
            if reading < 0:
                continue
        except ValueError:
            log.append("?")
        else:
            log.append(text)
        finally:
            log.append("|")
    return "".join(log)


def receipt_cells(values):
    return [f"{n:+0{width}d}" if n < 10 else f"{n:*^{width}x}"
            for width, n in enumerate(values, 4)]


def station_slots(requests):
    slots = ["", "", ""]
    missed = []
    for name, choices in requests:
        for index in choices:
            if not slots[index]:
                slots[index] = name
                break
        else:
            missed.append(name)
    return {"slots": slots, "missed": missed}


def altitude_trace(steps):
    level = 0
    peaks = [str(level) for step in steps if (level := level + step) > 0]
    return peaks, str(level)


def balance_cues(weights):
    if any(type(weight) is not int or weight < 0 for weight in weights):
        return None
    left = right = 0
    cues = []
    for weight in weights:
        if left <= right:
            left += weight
            cues.append("L")
        else:
            right += weight
            cues.append("R")
    return "".join(cues), left, right


def shelf_coordinates(point):
    if len(point) != 3 or any(type(coordinate) is not int for coordinate in point):
        return None
    x, y, z = point
    return x + y - z, abs(x - y), y + 2 * z


def terrace_label(n):
    if n < 0:
        return None
    for width in range(1, 20, 2):
        if n < width:
            return (n if width % 4 == 1 else width - 1 - n), width
        n -= width
    return None


def hallway_routes(doors):
    if any(type(source) is not str or type(target) is not str for source, target in doors.items()):
        return None
    stops = []
    for start in ("a", "b", "c"):
        seen = set()
        node = start
        while node in doors and node not in seen:
            seen.add(node)
            node = doors[node]
        stops.append((node, len(seen), node in seen))
    return stops


def balcony_events(s):
    opens = {')': '(', ']': '['}
    stack, closed = [], []
    for c in s:
        if c in "([":
            stack.append(c)
        elif c in opens and stack and stack[-1] == opens[c]:
            closed.append(stack.pop() + str(len(stack)))
        else:
            return None
    return closed if not stack else None


def cupboard_overlap(s):
    left, bar, right = s.partition("|")
    if not bar or any(c not in "abcd" for c in left + right):
        return None
    a, b = set(left), set(right)
    return "".join(sorted(a & b)), "".join(sorted(a - b)), len(right) - len(left)


def tile_margins(rows):
    if len(rows) != 3 or any(type(row) is not str or len(row) != 3 or set(row) - {"#", "."} for row in rows):
        return None
    return (
        [row.count("#") for row in rows],
        [sum(c == "#" for c in column) for column in zip(*rows)],
        sum(row[i] == "#" for i, row in enumerate(rows)),
    )


def banner_swaps(positions):
    if any(type(i) is not int or not 0 <= i < 3 for i in positions):
        return None
    banner = list("ABCD")
    for i in positions:
        banner[i], banner[i + 1] = banner[i + 1], banner[i]
    return "".join(banner), len(positions)


def spellbook_rewrite(rules):
    if any(type(src) is not str or len(src) != 1 or type(dst) is not str for src, dst in rules.items()):
        return None
    first = "".join(rules.get(c, c) for c in "cab")
    second = "".join(rules.get(c, c) for c in first)
    return first, second


def theater_lamps(switches):
    if len(switches) != 5 or any(type(switch) is not bool for switch in switches):
        return None
    a, b, c, d, e = switches
    return (
        a != b,
        (a and c) or (b and d),
        (c != d) == e,
        (a or d) != (b or c),
    )


def tasks():
    return [
        _literal(parcel_views, "eko"),
        _literal(badge_callbacks, ["pi", "oak", "rye", "moss"]),
        _literal(locker_overlay, ({"a": "oak", "b": "elm", "c": "fir"}, {"b": "ash", "d": "yew", "a": "ivy"})),
        _literal(crossed_threads, "abcdefgh"),
        _literal(tile_walker, ["ABC", "DEF", "GHI"]),
        _literal(canopy_paths, (("oak", ("ivy", "oak")), ("elm", "ivy"))),
        _literal(inspection_log, ["2", "-1", "oops", "03", "0", "9"]),
        _literal(receipt_cells, [-7, 26, 0, 42]),
        _literal(station_slots, [("elm", [1, 2]), ("ivy", [1, 0]), ("fir", []), ("ash", [0, 1]), ("yew", [2])]),
        _literal(altitude_trace, [4, -6, 2, 3, -1, -5]),
        _literal(balance_cues, [3, 1, 4, 2, 2, 0], inverse=True),
        _literal(shelf_coordinates, (3, -1, 2), inverse=True),
        _literal(terrace_label, 31, inverse=True),
        _literal(hallway_routes, {"a": "m", "m": "q", "b": "c", "c": "b"}, inverse=True),
        _literal(balcony_events, "([[]])[]", inverse=True),
        _literal(cupboard_overlap, "cabca|dbad", inverse=True),
        _literal(tile_margins, ["#.#", ".##", "..#"], inverse=True),
        _literal(banner_swaps, [1, 2, 0, 1, 0, 1], inverse=True),
        _literal(spellbook_rewrite, {"c": "ab", "a": "x", "b": ""}, inverse=True),
        _literal(theater_lamps, (True, False, True, False, True), inverse=True),
    ]
