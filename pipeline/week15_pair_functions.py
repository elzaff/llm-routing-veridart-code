from .week15_holdout import _function


def localized_caption(labels, locale):
    while locale:
        if locale in labels:
            return labels[locale]
        locale = locale.rpartition('-')[0]
    return labels.get('default')


def receipt_tax(lines):
    total = 0
    for cents, basis_points in lines:
        product = cents * basis_points
        rounded = (abs(product) + 5000) // 10000
        total += -rounded if product < 0 else rounded
    return total


def refill_calendar(start, count):
    from calendar import monthrange
    from datetime import date

    first = date.fromisoformat(start)
    start_month = first.year * 12 + first.month - 1
    out = []
    for offset in range(count):
        year, month = divmod(start_month + offset, 12)
        month += 1
        day = min(first.day, monthrange(year, month)[1])
        out.append(date(year, month, day).isoformat())
    return out


def render_placeholders(template, values):
    import re

    return re.sub(r'\{\{([A-Za-z_][A-Za-z0-9_]*)\}\}',
                  lambda match: values.get(match[1], match[0]), template)


def fold_note_lines(lines):
    notes = []
    current = []
    for line in lines:
        text = line.strip(' \t')
        if text and line[0] in ' \t':
            if current:
                current.append(text)
        else:
            if current:
                notes.append(' '.join(current))
            current = [text] if text else []
    if current:
        notes.append(' '.join(current))
    return notes


def config_delta(before, after):
    changes = []
    for key in sorted(before.keys() | after.keys()):
        if key not in after:
            changes.append((key, 'remove', None))
        elif key not in before or before[key] != after[key]:
            changes.append((key, 'set', after[key]))
    return changes


def move_tabs(tabs, start, stop, destination):
    if start == stop or start <= destination <= stop:
        return tabs[:]
    if destination < start:
        segments = (range(destination), range(start, stop), range(destination, start), range(stop, len(tabs)))
    else:
        segments = (range(start), range(stop, destination), range(start, stop), range(destination, len(tabs)))
    return [tabs[i] for segment in segments for i in segment]


def center_crop_box(width, height, aspect_width, aspect_height):
    from math import gcd

    divisor = gcd(aspect_width, aspect_height)
    unit_width, unit_height = aspect_width // divisor, aspect_height // divisor
    scale = min(width // unit_width, height // unit_height)
    if not scale:
        return None
    crop_width, crop_height = unit_width * scale, unit_height * scale
    return ((width - crop_width) // 2, (height - crop_height) // 2, crop_width, crop_height)


def compare_revisions(left, right):
    def parts(revision):
        numbers = [int(part) for part in revision.split('.')]
        while numbers and numbers[-1] == 0:
            numbers.pop()
        return numbers

    a, b = parts(left), parts(right)
    return (a > b) - (a < b)


def obscure_phone(text, keep):
    digits = '0123456789'
    hide = sum(char in digits for char in text) - keep
    out = []
    for char in text:
        if hide > 0 and char in digits:
            out.append('*')
            hide -= 1
        else:
            out.append(char)
    return ''.join(out)


def frames_to_timecode(frames, fps):
    seconds, frame = divmod(frames, fps)
    minutes, second = divmod(seconds, 60)
    hour, minute = divmod(minutes, 60)
    return f'{hour:02d}:{minute:02d}:{second:02d}:{frame:02d}'


def fifo_stock_cost(lots, requested):
    total = 0
    for units, unit_cost in lots:
        if not requested:
            break
        taken = min(requested, units)
        total += taken * unit_cost
        requested -= taken
    return total, requested


def rack_slot_label(slot):
    chars = []
    while slot:
        slot, digit = divmod(slot - 1, 26)
        chars.append(chr(ord('A') + digit))
    return ''.join(reversed(chars))


def locate_playback(durations, elapsed):
    for index, duration in enumerate(durations):
        if elapsed < duration:
            return index, elapsed
        elapsed -= duration
    return None


def booklet_sheets(pages):
    padded = (pages + 3) // 4 * 4
    sheets = []
    for offset in range(0, padded // 2, 2):
        order = (padded - offset, offset + 1, offset + 2, padded - offset - 1)
        sheets.append(tuple(page if page <= pages else None for page in order))
    return sheets


def wrap_work_order(text, width):
    lines = []
    line = []
    length = 0
    for word in text.split():
        if line and length + 1 + len(word) > width:
            lines.append(' '.join(line))
            line.clear()
            length = 0
        length += bool(line) + len(word)
        line.append(word)
    if line:
        lines.append(' '.join(line))
    return lines


def missing_returns(links):
    directed = set(links)
    return sorted((end, start) for start, end in directed if (end, start) not in directed)


def rotate_pick_grid(grid, turns):
    turns %= 4
    if turns == 1:
        return [list(row) for row in zip(*reversed(grid))]
    if turns == 2:
        return [row[::-1] for row in reversed(grid)]
    if turns == 3:
        return [list(row) for row in zip(*(reversed(row) for row in grid))]
    return [row[:] for row in grid]


def interpolate_reading(samples, timestamp):
    from bisect import bisect_left

    i = bisect_left(samples, timestamp, key=lambda sample: sample[0])
    if i == len(samples):
        return samples[-1][1]
    right_time, right_value = samples[i]
    if i == 0 or right_time == timestamp:
        return right_value
    left_time, left_value = samples[i - 1]
    return left_value + (right_value - left_value) * (timestamp - left_time) / (right_time - left_time)


def resolve_forwarding(forwarding, start):
    visited = set()
    while start in forwarding:
        if start in visited:
            return None
        visited.add(start)
        start = forwarding[start]
    return start


def tasks():
    return [
        _function(localized_caption,
                  'Return the caption for locale from the labels dict. If there is no exact key, '
                  'drop the final hyphen-separated component and try again until none remain. '
                  'Then use the "default" key, or None if absent. Match keys case-sensitively '
                  'and treat an empty caption as a match. Locale components are nonempty.',
                  [({'en': 'Open', 'default': 'Go'}, 'en-GB'),
                   ({'zh': 'open', 'zh-Hant': 'traditional'}, 'zh-Hant-TW'),
                   ({'es-MX': '', 'es': 'Abrir', 'default': 'Open'}, 'es-MX'),
                   ({'EN': 'Up', 'default': 'Down'}, 'en-US'),
                   ({'pt-BR': 'Abrir'}, 'pt'), ({}, 'ja')]),
        _function(receipt_tax,
                  'Return total tax in integer cents for a list of (signed cents, nonnegative rate '
                  'in basis points) pairs. Compute cents times rate divided by 10000 for each line; '
                  'round each line to the nearest cent, with exact halves away from zero, before summing.',
                  [([(1999, 750), (100, 500)],), ([],), ([(5, 1000), (5, 1000)],),
                   ([(-15, 1000), (-14, 1000), (9, 0)],), ([(10**20 + 5, 1000)],),
                   ([(24, 200), (26, 200), (-49, 100)],)]),
        _function(refill_calendar,
                  'Return count monthly refill dates as YYYY-MM-DD strings, starting with start, '
                  'a valid date in that format. Each later date uses the original day of the month '
                  'or the target month\'s last day if shorter. Dates stay within years 1–9999; '
                  'count is nonnegative.',
                  [('2025-01-31', 3), ('2024-01-31', 4), ('2099-12-30', 4),
                   ('2025-06-04', 0), ('0001-02-28', 1), ('2023-12-06', 3)]),
        _function(render_placeholders,
                  'Replace each {{key}} in template with values[key] when that key exists. A key '
                  'starts with an ASCII letter or underscore and continues with ASCII letters, digits, '
                  'or underscores. Scan left to right for nonoverlapping tokens, even next to extra '
                  'braces. Keep all other text as is, including unknown tokens. Values are strings; '
                  'do not scan inserted text again.',
                  [('Ship {{item}} to {{city}}', {'item': 'tea', 'city': 'Oslo'}),
                   ('{{a}}{{b}}{{a}}', {'a': '{{b}}', 'b': ''}),
                   ('{{x}}/{{y}}/{{_2}}', {'y': 'yes', '_2': r'\1'}),
                   ('{{9x}} {{a-b}} {{ a }} {{é}}', {'9x': 'no', 'é': 'no'}),
                   ('{{{a}}} {{A}}', {'a': 'ok'}), ('', {'a': 'unused'})]),
        _function(fold_note_lines,
                  'Convert a list of physical note lines without newline characters into full notes. '
                  'A line starting with neither a space nor a tab starts a note. A nonblank indented '
                  'line continues the current note, or is ignored if none is open. An empty or '
                  'space/tab-only line ends the current note. Strip spaces and tabs from each end of '
                  'every included line, join each note\'s pieces with one space, and return a list.',
                  [(['Check pump', '  at dawn', 'Order hose'],),
                   ([' orphan', '\talso orphan', 'open', '\tcontinued '],),
                   (['start', ' \t ', ' ignored', 'next', '\tadd', ''],),
                   (['A \t', ' B  C\t', 'D', 'E'],), ([],), (['', '   ', '\t'],)]),
        _function(config_delta,
                  'Compare two flat config dicts with string keys. Return changes as a list of '
                  'triples sorted by key. For each removed key include (key, "remove", None); '
                  'for each new or changed key include (key, "set", new_value). Use Python value '
                  'equality. A key present with value None is not a missing key.',
                  [({'mode': 'old', 'legacy': True}, {'mode': 'new', 'trace': False}),
                   ({'b': None}, {'a': None}), ({'x': 0, 'z': ''}, {'x': None, 'z': ''}),
                   ({'x': [1], 'b': {}}, {'x': [1], 'b': {'on': True}}),
                   ({}, {}), ({'c': 3, 'b': 2}, {})]),
        _function(move_tabs,
                  'Return a new list after moving tabs[start:stop] immediately before the tab at '
                  'zero-based index destination in the original list. All indices are nonnegative '
                  'and at most len(tabs), with start <= stop. Destination len(tabs) means the end. '
                  'If start <= destination <= stop, leave the order unchanged. Do not modify tabs.',
                  [(['a', 'b', 'c', 'd', 'e'], 1, 3, 5),
                   (list('abcdefg'), 1, 3, 5), (list('abcde'), 2, 4, 0),
                   (list('abcd'), 1, 3, 2), (list('abcd'), 1, 3, 3), (list('abcd'), 2, 2, 0),
                   ([], 0, 0, 0)]),
        _function(center_crop_box,
                  'Find the largest positive integer-pixel rectangle with aspect ratio exactly '
                  'aspect_width:aspect_height that fits within width by height pixels. All inputs '
                  'are positive integers. Return (left, top, crop_width, crop_height), centering '
                  'the rectangle with any extra pixel on the right or bottom. Return None if no '
                  'such rectangle fits.',
                  [(11, 9, 3, 2), (16, 9, 32, 18), (4, 2, 5, 1),
                   (10, 14, 4, 6), (12, 4, 1, 1), (4, 12, 1, 1)]),
        _function(compare_revisions,
                  'Compare two firmware revisions as sequences of numeric components separated '
                  'by dots. Missing trailing components count as zero. Each component contains '
                  '1 to 18 ASCII digits and may have leading zeros. Return -1, 0, or 1 '
                  'according to whether left is lower, equal, or higher.',
                  [('2.10', '2.9'), ('1.0.00', '01'), ('0.00', '0'),
                   ('1.0', '1.0.1'), ('1.009.3', '1.9.2.9'), ('1.99', '2')]),
        _function(obscure_phone,
                  'Replace all but the last keep ASCII digits in text with asterisks. Preserve '
                  'all other characters and their positions, including non-ASCII digits. Keep is '
                  'a nonnegative integer; if it exceeds the ASCII digit count, change nothing.',
                  [('+1 (555) 0100', 4), ('42--9', 0), ('42--9', 8), ('no digits!', 0),
                   ('١-2-３-4', 1), ('00 0\t0', 2)]),
        _function(frames_to_timecode,
                  'Convert a nonnegative count of elapsed frames at positive integer fps into '
                  'HH:MM:SS:FF. FF counts frames since the last full second, starting at zero. '
                  'Use at least two decimal digits per field and do not wrap hours at 24.',
                  [(1801, 30), (0, 24), (1499, 25), (25 * 3600 * 24 + 24, 24),
                   (120 * 3600 + 119, 120), (105 * 3600, 1)]),
        _function(fifo_stock_cost,
                  'Fill an order of requested units from lots in input order. Each lot is '
                  '(available_units, unit_cost_in_cents); take as many units as still needed '
                  'before moving to the next lot. Return (total_cost_in_cents, unfilled_units). '
                  'All numbers are nonnegative integers. Do not alter the lots.',
                  [([(2, 100), (3, 80)], 3), ([], 4), ([(4, 9)], 0),
                   ([(0, 9), (1, 0), (3, 7)], 5), ([(4, 9), (9, 1)], 4),
                   ([(3, 4), (5, 1)], 2)]),
        _function(rack_slot_label,
                  'Convert positive one-based slot number to its uppercase rack label. The labels '
                  'run A through Z, then AA through AZ, BA through BZ, and so on. Use all labels '
                  'of a given length in alphabetical order before going to the next length.',
                  [(28,), (1,), (26,), (52,), (702,), (703,)]),
        _function(locate_playback,
                  'Given a list of nonnegative integer track durations and nonnegative integer '
                  'elapsed time, return (zero_based_track_index, offset_in_track). Tracks play '
                  'in list order without gaps. An exact boundary belongs to the next positive-length '
                  'track; zero-length tracks are skipped but still count toward the index. '
                  'Return None at or beyond the end.',
                  [([10, 5], 12), ([5, 4], 5), ([0, 3, 0, 2], 3), ([2, 0, 4], 6),
                   ([0, 0], 0), ([], 7), ([7, 3], 0)]),
        _function(booklet_sheets,
                  'Arrange pages of a folded booklet on print sheets. Number actual pages from 1 '
                  'and pad at the end to a multiple of four. For each sheet from outside to '
                  'inside, take the highest, lowest, next-lowest, and next-highest remaining '
                  'page numbers, in that order, then remove them. Return a list of these '
                  'four-tuples, using None for padded pages. Pages is a nonnegative integer.',
                  [(6,), (0,), (1,), (4,), (9,), (12,)]),
        _function(wrap_work_order,
                  'Split text into words on whitespace as str.split() does. Greedily fit as '
                  'many whole words as possible onto each line of at most width characters, with '
                  'one space between words. Put an overlong word on its own line without splitting '
                  'it. Return a list of lines. Width is positive.',
                  [('check oil and belts', 9), (' \n\t ', 5), ('a longer b cc', 3),
                   ('ab\tcd  e\nf', 5), ('one oversized', 1), ('é äbc zz', 5)]),
        _function(missing_returns,
                  'An office shuttle map lists directed links as (start, end) pairs of stop names. '
                  'For each link missing its reverse, return that reverse link as a tuple, '
                  'with no duplicates. Sort the list by start name, then end name. Links from '
                  'a stop to itself require nothing.',
                  [([('hall', 'annex'), ('annex', 'yard')],), ([],),
                   ([('a', 'b'), ('b', 'a'), ('a', 'a')],),
                   ([('c', 'b'), ('c', 'b'), ('a', 'b'), ('z', 'a')],),
                   ([('A', 'a'), ('p', 'q'), ('q', 'p')],), ([('x', 'x')],)]),
        _function(rotate_pick_grid,
                  'Return the warehouse pick grid after turns clockwise quarter-turns. Negative '
                  'turns mean counterclockwise quarter-turns. The grid is a list of lists, either '
                  'empty or rectangular with at least one column. Return the rotated grid as '
                  'a list of lists without changing the input.',
                  [([['A', 'B', 'C'], ['D', 'E', 'F']], 1),
                   ([[1, 2], [3, 4], [5, 6]], -1), ([[1, 2, 3]], 2),
                   ([[1], [2], [3]], 5), ([[1, 2], [3, 4]], 4), ([], -2)]),
        _function(interpolate_reading,
                  'Estimate a gauge reading at timestamp. Samples is a nonempty list of '
                  '(timestamp, value) integer pairs in strictly increasing timestamp order. '
                  'Inputs have absolute values at most 10**9. Use exact recorded values when '
                  'available and clamp queries outside the sample range to the closest endpoint '
                  'value. Between samples, use linear interpolation.',
                  [([(0, 10), (4, 20)], 1), ([(3, 7), (9, 42)], -2),
                   ([(3, 7), (9, 42)], 11), ([(1, 0), (2, 8), (20, -8)], 2),
                   ([(0, 999), (4, 2), (8, -4)], 7), ([(100, -5)], 1000)]),
        _function(resolve_forwarding,
                  'Given a dict from desk extension strings to their forwarding destinations, '
                  'follow links from start until reaching an extension without a forwarding entry. '
                  'Return that extension, or None if the chain reaches a cycle. Only follow links '
                  'reachable from start.',
                  [({'10': '20', '20': '30'}, '10'), ({}, '10'),
                   ({'a': 'b', 'b': 'c', 'c': 'b'}, 'a'), ({'x': 'x'}, 'x'),
                   ({'a': 'b', 'x': 'y', 'y': 'x'}, 'a'), ({'go': '', '': 'desk'}, 'go')]),
    ]
