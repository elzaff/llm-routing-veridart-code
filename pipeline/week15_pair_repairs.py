"""Independent Python bug-fixing tasks for the Week 15 holdout."""

from .schema import Task
from .week15_holdout import _function


def discard_edits(actions):
    text = []
    for action in actions:
        if action is None:
            if text:
                text.pop()
        else:
            text.append(action)
    return ''.join(text)


def archive_ranges(pages):
    out = []
    for page in sorted(set(pages)):
        if out and out[-1][1] + 1 == page:
            out[-1] = out[-1][0], page
        else:
            out.append((page, page))
    return out


def enabled_names(defaults, overrides):
    return sorted(name for name, on in (defaults | overrides).items() if on)


def read_manifest_csv(text):
    from csv import reader
    from io import StringIO

    return [row for row in reader(StringIO(text, newline='')) if row]


def byte_caption(text, limit):
    return text.encode('utf-8')[:limit].decode('utf-8', errors='ignore')


def run_minutes(events, end):
    total = 0
    start = None
    for minute, running in events:
        if running and start is None:
            start = minute
        elif not running and start is not None:
            total += minute - start
            start = None
    return total if start is None else total + end - start


def compass_turn(current, target):
    return (target - current + 180) % 360 - 180


def crop_pixels(image, top, left, height, width, fill):
    rows = len(image)
    cols = len(image[0]) if rows else 0
    return [[image[r][c] if 0 <= r < rows and 0 <= c < cols else fill
             for c in range(left, left + width)]
            for r in range(top, top + height)]


def accept_reservations(stock, requests):
    remaining = stock.copy()
    accepted = []
    for sku, qty in requests:
        available = remaining.get(sku, 0)
        enough = qty <= available
        accepted.append(enough)
        if enough:
            remaining[sku] = available - qty
    return accepted


def marked_board(height, width, marks):
    board = [[0] * width for _ in range(height)]
    for row, col in marks:
        board[row][col] = 1
    return board


def resolve_swatch(palette, name):
    seen = set()
    while name in palette and name not in seen:
        seen.add(name)
        value = palette[name]
        if not value.startswith('@'):
            return value
        name = value[1:]
    return None


def overlay_options(base, patch):
    result = base.copy()
    for key, value in patch.items():
        if value is None:
            result.pop(key, None)
        elif isinstance(value, dict):
            old = result.get(key)
            result[key] = overlay_options(old if isinstance(old, dict) else {}, value)
        else:
            result[key] = value
    return result


def decode_samples(data, size):
    return [int.from_bytes(data[i:i + size], 'little', signed=True)
            for i in range(0, len(data) - size + 1, size)]


def fold_match_spans(text, needle):
    positions = {0: 0}
    parts = []
    offset = 0
    for i, char in enumerate(text, 1):
        part = char.casefold()
        parts.append(part)
        offset += len(part)
        positions[offset] = i
    folded = ''.join(parts)
    key = needle.casefold()
    return [(start, positions[i + len(key)]) for i, start in positions.items()
            if i + len(key) in positions and folded.startswith(key, i)]


def fill_cistern(capacity, start, changes):
    level = start
    for change in changes:
        level = min(capacity, max(0, level + change))
    return level


def match_claim_tags(events):
    from collections import defaultdict, deque

    waiting = defaultdict(deque)
    matches = []
    for i, (action, tag) in enumerate(events):
        if action == 'issue':
            waiting[tag].append(i)
        elif waiting.get(tag):
            matches.append((waiting[tag].popleft(), i))
    return matches


def retry_delays(outcomes, base, cap):
    delay = base
    waits = []
    for ok in outcomes:
        if ok:
            waits.append(0)
            delay = base
        else:
            waits.append(delay)
            delay = min(cap, 2 * delay)
    return waits


def choose_container(item, options):
    from math import prod

    item = sorted(item)
    fits = ((price, prod(dims), i, label) for i, (label, dims, price) in enumerate(options)
            if all(edge <= side for edge, side in zip(item, sorted(dims))))
    best = min(fits, default=None)
    return None if best is None else best[-1]


def recipe_scale(ingredients, original_servings, servings):
    from math import gcd

    scaled = []
    for name, num, den in ingredients:
        num *= servings
        den *= original_servings
        factor = gcd(num, den)
        scaled.append((name, num // factor, den // factor))
    return scaled


def peak_cloakroom(visits):
    changes = {}
    for arrival, departure in visits:
        changes[arrival] = changes.get(arrival, 0) + 1
        changes[departure] = changes.get(departure, 0) - 1
    count = peak = 0
    for time in sorted(changes):
        count += changes[time]
        peak = max(peak, count)
    return peak


def tasks() -> list[Task]:
    return [
        _function(
            discard_edits,
            'Each string in actions appends a whole chunk of text, even if empty. None undoes '
            'the most recent remaining chunk if any. Return the final concatenated string.',
            [(['x', 'y', None],), (['abc', None],), ([None, 'a', None, None],),
             (['hello', '', None, ' world'],), ([],), (['ab', 'cd', None, 'e'],)],
            bug="text = ''\nfor a in actions:\n    text = text[:-1] if a is None else text + a\nreturn text",
        ),
        _function(
            archive_ranges,
            'Return a sorted list of (first, last) inclusive tuples for the maximal consecutive '
            'ranges of integer page IDs. Ignore duplicates. Include singleton ranges.',
            [([1, 2, 4],), ([3, 3, 4, 2],), ([],), ([-2, -1, 0, 2],), ([7, 7, 7],)],
            bug="out = []\nfor p in sorted(pages):\n"
                "    if out and p == out[-1][1] + 1:\n        out[-1] = (out[-1][0], p)\n"
                "    else:\n        out.append((p, p))\nreturn out",
        ),
        _function(
            enabled_names,
            'Given two dictionaries mapping string keys to booleans, override defaults with '
            'explicit settings from overrides, including new keys and false values. Return '
            'a sorted list of keys whose final setting is true.',
            [({'a': True}, {'b': True}), ({'m': True}, {'m': False}), ({}, {'z': False}),
             ({'a': False, 'b': True}, {'b': False, 'c': True, 'a': True}), ({}, {})],
            bug="return sorted(k for k in defaults.keys() | overrides.keys() if defaults.get(k) or overrides.get(k))",
        ),
        _function(
            read_manifest_csv,
            'Parse valid comma-delimited CSV text with the standard Excel dialect. Return all records '
            'as lists of field strings, with no header handling or whitespace trimming. Skip empty lines '
            'between records, but keep records containing an empty field. Line endings can be LF or CRLF; '
            'preserve line endings inside quoted fields.',
            [('dock,crates\nwest,12\n',), ('"Sky, Inc.",open\n',), ('"say ""hi""",done',),
             ('before,"line\r\nnext",after\r\n',), ('\n""\n,\n \n',), ('',)],
            bug="return [line.split(',') for line in text.splitlines() if line]",
        ),
        _function(
            byte_caption,
            'Return the longest prefix of the Unicode string text whose UTF-8 encoding fits '
            'in limit bytes (a nonnegative integer). Never split a code point.',
            [('hello', 3), ('éclair', 1), ('界ab', 4), ('aéz', 2), ('ß', 2), ('', 0), ('x', 0)],
            bug='return text[:limit]',
        ),
        _function(
            run_minutes,
            'A machine starts off at minute 0. Each (minute, running_bool) event sets its state at that '
            'minute; the state lasts until the next event or end. Return the total number of minutes it '
            'was running through time end, excluding end itself. Event times are nondecreasing integers '
            'between 0 and end. Apply events at the same minute in input order.',
            [([(2, True), (6, False)], 10), ([(0, True), (4, True), (7, False)], 10),
             ([(1, True), (3, True)], 9), ([(1, False), (3, True), (3, False), (3, True)], 7),
             ([(0, False), (4, False)], 4), ([], 15), ([(0, True), (4, False), (9, True)], 12)],
            bug="total = 0\n"
                "start = None\n"
                "for minute, running in events:\n"
                "    if running:\n"
                "        start = minute\n"
                "    elif start is not None:\n"
                "        total += minute - start\n"
                "        start = None\n"
                "return total if start is None else total + end - start",
        ),
        _function(
            compass_turn,
            'Return the shortest signed turn in degrees from current to target. Adding the result to '
            'current must give target modulo 360. Positive is clockwise; an exact half-turn must be '
            '-180, not 180. Inputs are integers and need not be normalized.',
            [(355, 10), (10, 355), (27, 207), (-90, 90), (720, 0), (10**25, -10**25)],
            bug='return (target - current) % 360',
        ),
        _function(
            crop_pixels,
            'Return a height-by-width list of lists from the rectangular list image, using the signed, '
            'zero-based source coordinates (top, left) for the first output cell. Output cell (r, c) '
            'uses image[top + r][left + c] if that position exists, and fill otherwise. Height and '
            'width are nonnegative and the source can be empty.',
            [([[1, 2], [3, 4]], 1, 0, 1, 2, 0), ([[1, 2], [3, 4]], -1, -1, 3, 3, 9),
             ([[1, 2]], 0, 1, 2, 3, -1), ([], 0, 0, 2, 2, 7), ([[], []], 0, -2, 2, 0, 1),
             ([[5]], -5, 0, 1, 1, 0), ([[1]], 0, 0, 0, 3, 0)],
            bug="rows = len(image)\n"
                "cols = len(image[0]) if rows else 0\n"
                "return [[image[r][c] if r < rows and c < cols else fill\n"
                "         for c in range(left, left + width)]\n"
                "        for r in range(top, top + height)]",
        ),
        _function(
            accept_reservations,
            'Process (sku, positive_qty) requests in order against stock, a dictionary of nonnegative '
            'integer quantities. Accept a request only if its entire quantity is available, then deduct it. '
            'A rejected request consumes nothing. Missing SKUs have zero stock. Return one bool per '
            'request without changing the input dictionary.',
            [({'pen': 3}, [('pen', 2), ('pen', 1)]), ({'pen': 3}, [('pen', 5), ('pen', 3)]),
             ({'cup': 1, 'lamp': 3}, [('cup', 2), ('lamp', 2), ('cup', 1), ('lamp', 2), ('lamp', 1)]),
             ({}, [('missing', 1), ('missing', 2)]), ({'cup': 0}, [('cup', 1)]), ({'pen': 4}, [])],
            bug="remaining = stock.copy()\n"
                "accepted = []\n"
                "for sku, qty in requests:\n"
                "    remaining[sku] = remaining.get(sku, 0) - qty\n"
                "    accepted.append(remaining[sku] >= 0)\n"
                "return accepted",
        ),
        _function(
            marked_board,
            'Return a height-by-width list of lists of integers. Cells listed as zero-based '
            '(row, column) pairs in marks contain 1; all other cells contain 0. Dimensions '
            'may be zero, and any supplied coordinates are in bounds. Duplicates are allowed.',
            [(1, 4, [(0, 1), (0, 3)]), (3, 4, [(0, 0), (1, 1), (1, 1), (2, 3)]),
             (3, 1, [(1, 0)]), (0, 5, []), (3, 0, []), (2, 2, [])],
            bug="board = [[0] * width] * height\n"
                "for row, col in marks:\n"
                "    board[row][col] = 1\n"
                "return board",
        ),
        _function(
            resolve_swatch,
            'Look up name in palette, a dictionary of strings to strings. Values starting with @ '
            'refer to the name after @. Follow aliases until you reach a value not starting with @ and '
            'return that value unchanged. Return None if any required name is absent or a cycle is found.',
            [({'accent': '@navy', 'navy': '#004'}, 'accent'),
             ({'accent': '@primary', 'primary': '@blue', 'blue': '#00f'}, 'accent'),
             ({'a': '@b', 'b': '@c'}, 'a'), ({'a': '@b', 'b': '@a'}, 'a'),
             ({'a': '@a', 'b': ''}, 'a'), ({'a': '@a', 'b': ''}, 'b'), ({}, 'lost')],
            bug="value = palette.get(name)\n"
                "return palette.get(value[1:]) if value and value.startswith('@') else value",
        ),
        _function(
            overlay_options,
            'Apply a patch dictionary to a base dictionary without modifying either input. At each '
            'level, a patch value of None deletes its key. A dictionary value recursively patches the '
            'existing dictionary at that key, or an empty dictionary if the old value is absent or not a '
            'dictionary. Store the resulting dictionary even if empty. All other values replace the '
            'old value, including lists and falsey values. Unmentioned keys remain unchanged.',
            [({'mode': 'day', 'flag': True}, {'mode': 'night', 'flag': None}),
             ({'view': {'zoom': 2, 'line': True}}, {'view': {'line': None}}),
             ({'theme': 4}, {'theme': {'remove': None, 'name': 'moss'}}),
             ({}, {'outer': {'inner': {'gone': None}}}),
             ({'a': {'b': {'c': 3, 'd': 4}, 'x': None}}, {'a': {'b': {}}}),
             ({'a': [1, 2], 'b': False, 'c': 8}, {'a': [], 'b': 0, 'c': False}), ({'x': None}, {})],
            bug="result = base.copy()\n"
                "for key, value in patch.items():\n"
                "    if value is None:\n"
                "        result.pop(key, None)\n"
                "    else:\n"
                "        result[key] = value\n"
                "return result",
        ),
        _function(
            decode_samples,
            'Split a bytes object into consecutive size-byte samples from its start, discarding any '
            'short final sample. Decode each complete sample as a signed little-endian two\'s-complement '
            'integer and return a list in input order. Size is a positive integer.',
            [(b'\x02\x01\x01\x02', 2), (b'\xff\x7f\x80\x00', 1),
             (b'\x00\x80\xff\xff\xff\x7f', 2), (b'\xff\xff\xff\x01\x00', 3),
             (b'\xff', 2), (b'', 4), (b'\x01\x00\x40', 2)],
            bug="return [int.from_bytes(data[i:i + size], 'little')\n"
                "        for i in range(0, len(data), size)]",
        ),
        _function(
            fold_match_spans,
            'Return the (start, end) pairs for substrings of text whose str.casefold() exactly equals '
            'needle.casefold(). Use zero-based Python string indices into the original text, with end '
            'excluded. Include overlapping matches and order by start, then end. Both endpoints must '
            'fall between original characters: a match cannot use only part of an expanded character '
            'such as ß folding to ss. Needle is nonempty; do not normalize Unicode.',
            [('Banana', 'ANA'), ('aStraßeZ', 'SSE'), ('ßs', 's'), ('Aßßx', 'ss'),
             ('İxI', 'i'), ('KK', 'k'), ('', 'x')],
            bug="folded = text.casefold()\n"
                "key = needle.casefold()\n"
                "return [(i, i + len(key)) for i in range(len(folded)) if folded.startswith(key, i)]",
        ),
        _function(
            fill_cistern,
            'A tank holds at most capacity units and starts at start units (0 <= start <= capacity). '
            'Apply the signed integer changes in order, clamping the contents to [0, capacity] after '
            'each change. Overflow is lost and an empty tank cannot be drawn below zero. Return the '
            'final contents. Capacity is a nonnegative integer.',
            [(10, 4, [3, -2]), (10, 8, [7, -5]), (10, 3, [-7, 4]),
             (10, 0, [50, -15, 9, 9, -1]), (0, 0, [3, -7]), (5, 5, [])],
            bug='return min(capacity, max(0, start + sum(changes)))',
        ),
        _function(
            match_claim_tags,
            'Process events in order as (action, tag) pairs, where action is issue or claim and tag is '
            'a string. Each claim consumes the earliest unclaimed issue of that tag that came before '
            'it. Ignore unmatched claims. Return (issue_index, claim_index) pairs in claim order, '
            'using zero-based indices in the entire event list.',
            [([('issue', 'A'), ('claim', 'A'), ('claim', 'A')],),
             ([('issue', 'A'), ('issue', 'A'), ('claim', 'A'), ('claim', 'A')],),
             ([('claim', 'x'), ('issue', 'x'), ('issue', 'y'), ('issue', 'x'),
               ('claim', 'y'), ('claim', 'x'), ('claim', 'z')],),
             ([('issue', ''), ('issue', ''), ('claim', '')],),
             ([('claim', 'x'), ('issue', 'x')],), ([],)],
            bug="waiting = {}\n"
                "matches = []\n"
                "for i, (action, tag) in enumerate(events):\n"
                "    if action == 'issue':\n"
                "        waiting.setdefault(tag, []).append(i)\n"
                "    elif waiting.get(tag):\n"
                "        matches.append((waiting[tag].pop(), i))\n"
                "return matches",
        ),
        _function(
            retry_delays,
            'Each boolean outcome records one attempt: True means success. Return a list with zero '
            'for each success, base for the first failure after a success or at the start, and double '
            'the previous delay (at most cap) for each consecutive failure. Base and cap are positive '
            'integers with base <= cap.',
            [([False, False, False, True], 2, 5), ([False, True, False], 2, 5),
             ([True, False, False, True, True, False, False], 3, 50),
             ([False, False, False, True, False], 1, 2), ([False, True, False], 4, 4), ([], 1, 3)],
            bug="delay = base\n"
                "waits = []\n"
                "for ok in outcomes:\n"
                "    if ok:\n"
                "        waits.append(0)\n"
                "    else:\n"
                "        waits.append(delay)\n"
                "        delay = min(cap, 2 * delay)\n"
                "return waits",
        ),
        _function(
            choose_container,
            'The item and each container have three positive integer dimensions. Options are '
            '(label, dimensions, price) triples. The item fits if some permutation of its dimensions '
            'is no larger than the corresponding container dimensions. Return the label of the fitting '
            'option with the lowest price, then smallest container volume, then earliest input position. '
            'Return None if no option fits. Prices are nonnegative integers.',
            [((2, 3, 4), [('small', (2, 3, 3), 1), ('fit', (2, 3, 5), 3)]),
             ((4, 2, 3), [('exact', (2, 3, 4), 5), ('oversize', (5, 5, 5), 6)]),
             ((1, 2, 3), [('large', (5, 2, 3), 5), ('compact', (3, 2, 2), 5)]),
             ((2, 2, 2), [('z', (2, 2, 4), 3), ('a', (4, 2, 2), 3)]),
             ((9, 3, 2), [('shallow', (8, 8, 8), 0)]), ((1, 1, 1), []),
             ((1, 2, 3), [('tight', (1, 2, 3), 8), ('cheap', (4, 4, 4), 0)])],
            bug="from math import prod\n"
                "fits = ((price, prod(dims), i, label) for i, (label, dims, price) in enumerate(options)\n"
                "        if all(edge <= side for edge, side in zip(item, dims)))\n"
                "best = min(fits, default=None)\n"
                "return None if best is None else best[-1]",
        ),
        _function(
            recipe_scale,
            'Ingredients are (name, numerator, denominator) triples with nonnegative integer numerators '
            'and positive integer denominators. Scale each quantity by servings / original_servings. '
            'Return triples in input order, keeping repeated names, with each fraction reduced to lowest '
            'terms (denominator 1 for zero). Both serving counts are integers; original_servings is positive '
            'and servings is nonnegative.',
            [([('milk', 1, 2), ('salt', 2, 3)], 2, 4),
             ([('milk', 1, 2), ('salt', 2, 3)], 4, 3), ([('oil', 6, 8), ('oil', 0, 7)], 2, 3),
             ([('oats', 10**30 + 1, 2)], 3, 5), ([('rice', 3, 5)], 2, 0), ([], 1, 3)],
            bug="from math import gcd\n"
                "scale = servings // original_servings\n"
                "scaled = []\n"
                "for name, num, den in ingredients:\n"
                "    num *= scale\n"
                "    factor = gcd(num, den)\n"
                "    scaled.append((name, num // factor, den // factor))\n"
                "return scaled",
        ),
        _function(
            peak_cloakroom,
            'Each visit is an (arrival, departure) pair of integer times with arrival <= departure. '
            'A visitor counts as present from arrival inclusive to departure exclusive. Return the '
            'maximum number present at any time, or 0 if nobody is ever present. Visits may be in any order.',
            [([(1, 4), (2, 5)],), ([(0, 2), (2, 3), (2, 7)],),
             ([(8, 8), (0, 0)],), ([(0, 5), (4, 4), (4, 4)],),
             ([(3, 9), (-4, 5), (3, 7), (-3, 3)],), ([],)],
            bug="events = [(t, 1) for t, _ in visits] + [(t, -1) for _, t in visits]\n"
                "count = peak = 0\n"
                "for _, delta in sorted(events, key=lambda e: (e[0], -e[1])):\n"
                "    count += delta\n"
                "    peak = max(peak, count)\n"
                "return peak",
        ),
    ]
