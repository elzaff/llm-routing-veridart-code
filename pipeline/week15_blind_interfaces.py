from textwrap import dedent

from .schema import Task
from .week15_holdout import _function


def parse_label_pairs(text):
    if not text:
        return []
    pairs = []
    key = None
    part = []
    escaped = False
    for char in text:
        if escaped:
            if char not in ';=\\':
                return None
            part.append(char)
            escaped = False
        elif char == '\\':
            escaped = True
        elif char == '=' and key is None:
            key = ''.join(part)
            if not key:
                return None
            part.clear()
        elif char == ';':
            if key is None:
                return None
            pairs.append((key, ''.join(part)))
            key = None
            part.clear()
        else:
            part.append(char)
    if escaped or key is None:
        return None
    pairs.append((key, ''.join(part)))
    return pairs


def format_binary_quota(byte_count):
    if byte_count < 1024:
        return f'{byte_count} B'
    for unit, size in (('GiB', 1024**3), ('MiB', 1024**2), ('KiB', 1024)):
        if byte_count >= size:
            tenths = (byte_count * 10 + size // 2) // size
            return f'{tenths // 10}.{tenths % 10} {unit}'


def replay_tab_history(events):
    history = []
    cursor = -1
    for action, argument in events:
        if action == 'visit' or (action == 'replace' and cursor == -1):
            cursor += 1
            del history[cursor:]
            history.append(argument)
        elif action == 'replace':
            history[cursor] = argument
        elif cursor != -1:
            if action == 'back':
                cursor = max(0, cursor - argument)
            else:
                cursor = min(len(history) - 1, cursor + argument)
    return history, cursor


def resolve_locale_variant(requested, supported, default):
    available = {}
    for locale in supported:
        available.setdefault(locale.lower().replace('_', '-'), locale)
    for locale in requested:
        candidate = locale.lower().replace('_', '-')
        while candidate:
            if candidate in available:
                return available[candidate]
            candidate = candidate.rpartition('-')[0]
    return default


def reconcile_feature_settings(layers):
    def apply(target, layer):
        for key, value in layer.items():
            if value is None:
                target.pop(key, None)
            elif isinstance(value, dict):
                current = target.get(key)
                if not isinstance(current, dict):
                    current = target[key] = {}
                apply(current, value)
            else:
                target[key] = value

    result = {}
    for layer in layers:
        apply(result, layer)
    return result


def resolve_batch_outcomes(request_ids, replies):
    selected = {}
    for request_id, status, payload in replies:
        previous = selected.get(request_id)
        if previous is None or not 200 <= previous[0] <= 299:
            selected[request_id] = status, payload
    return [(request_id, *selected.get(request_id, (None, None))) for request_id in request_ids]


def allocate_receipt_discount(line_amounts, discount_cents):
    if discount_cents == 0:
        return [0] * len(line_amounts)
    total = sum(line_amounts)
    shares = []
    remainders = []
    for amount in line_amounts:
        share, remainder = divmod(amount * discount_cents, total)
        shares.append(share)
        remainders.append(remainder)
    left = discount_cents - sum(shares)
    if left:
        order = sorted(range(len(shares)), key=remainders.__getitem__, reverse=True)
        for position in range(left):
            shares[order[position]] += 1
    return shares


def route_topic_events(routes, topics):
    parsed_routes = []
    for pattern, destination in routes:
        parts = pattern.split('.')
        subtree = parts[-1] == '#'
        if subtree:
            parts.pop()
        parsed_routes.append((parts, subtree, destination))
    deliveries = []
    for topic in topics:
        segments = topic.split('.')
        recipients = {}
        for parts, subtree, destination in parsed_routes:
            count = len(parts)
            if len(segments) < count or (not subtree and len(segments) != count):
                continue
            if all(part == '*' or part == segment for part, segment in zip(parts, segments)):
                recipients[destination] = None
        deliveries.append(list(recipients))
    return deliveries


def collect_alert_page(alerts, after, limit):
    page = []
    for alert_id, muted in alerts:
        if len(page) == limit:
            break
        if not muted and (after is None or alert_id > after):
            page.append(alert_id)
    return page


def rename_metric_labels(labels, renames):
    return [renames.get(label, label) for label in labels]


def read_csv_column(text, field):
    import csv
    import io

    rows = csv.reader(io.StringIO(text, newline=''))
    header = next(rows, [])
    if field not in header:
        return []
    index = header.index(field)
    return [row[index] for row in rows]


def keep_recent_device_events(events, per_device):
    counts = {}
    kept = []
    for event in reversed(events):
        device, _ = event
        count = counts.get(device, 0)
        if count < per_device:
            kept.append(event)
            counts[device] = count + 1
    kept.reverse()
    return kept


def tasks() -> list[Task]:
    return [
        _function(
            parse_label_pairs,
            "Parse an encoded string of label assignments. Separate assignments at unescaped `;`, "
            "and split each assignment at its first unescaped `=`. Any further `=` in the same "
            "assignment is part of its value. A backslash escapes only `;`, `=`, or another backslash; "
            "include the escaped character literally in the key or value. Return a list of (key, value) "
            "tuples in input order, preserving repeated keys and all whitespace. An empty input returns "
            "an empty list. Return None if any assignment lacks a separator, has an empty key, or "
            "contains an invalid escape (including a dangling backslash). Values may be empty.",
            [
                ('zone=east;active=yes',),
                (r'display\=name=South\; West;path=logs\\day;expr=x=y',),
                ('ключ=; ключ = 1 ;ключ=last',),
                ('',),
                ('ok=1;missing',),
                ('ok=1;=empty-key',),
                ('ok=1;',),
                (r'unknown=\q',),
                ('bad=end\\',),
            ],
        ),
        _function(
            format_binary_quota,
            "Format a nonnegative integer byte count smaller than 1024**4. Below 1024, return the "
            "integer followed by ` B`. Otherwise choose the largest of KiB (1024 bytes), MiB (1024**2 "
            "bytes), and GiB (1024**3 bytes) that does not exceed the byte count. Express the count in "
            "that unit with exactly one decimal place, rounding ties up, followed by one space and the "
            "unit name. Choose the unit before rounding; do not promote a rounded 1024.0 to the next unit.",
            [
                (2048,),
                (0,),
                (1023,),
                (1024,),
                (1280,),
                (1024**2 - 1,),
                (1024**2,),
                (1024**3 + 1024**3 // 4 - 1,),
                (1024**4 - 1,),
            ],
        ),
        _function(
            replay_tab_history,
            "Replay browser tab events starting with no history. Events are (action, argument) tuples: "
            "`visit` and `replace` take a URL string; `back` and `forward` take a nonnegative integer "
            "step count. A visit drops all entries after the current one, then appends a new current "
            "entry (even for the same URL). Replace updates the current entry without dropping forward "
            "history, or creates the first entry if history is empty. Back and forward move the cursor "
            "without changing history, clamping to the first or last entry, and do nothing when empty. "
            "Return (list of URLs in history order, zero-based cursor or -1 if empty).",
            [
                ([('visit', '/home'), ('visit', '/orders'), ('back', 1)],),
                ([],),
                ([('back', 4), ('forward', 1)],),
                ([('replace', '/start'), ('visit', '/a'), ('visit', '/a')],),
                ([('visit', 'a'), ('visit', 'b'), ('visit', 'c'), ('back', 2),
                  ('replace', 'x'), ('forward', 1)],),
                ([('visit', 'a'), ('visit', 'b'), ('visit', 'c'), ('back', 99),
                  ('visit', 'd'), ('forward', 9)],),
                ([('visit', 'a'), ('visit', 'b'), ('back', 1), ('forward', 0)],),
            ],
        ),
        _function(
            resolve_locale_variant,
            "Select a supported locale. Requested and supported are lists of nonempty locale tags with "
            "nonempty ASCII alphanumeric subtags separated by hyphens or underscores. For matching only, "
            "lowercase tags and replace underscores with hyphens. For each requested tag in order, try "
            "its full normalized tag first, then repeatedly remove its rightmost subtag and separator "
            "until it matches or has no subtags left. Return the original spelling of the first supported "
            "entry matching that candidate. Do not match a longer supported tag by prefix alone. If all "
            "requests fail, return default unchanged, even if it is not supported.",
            [
                (['fr-CA', 'en'], ['en', 'fr'], 'en'),
                (['ZH_hant_tw'], ['zh', 'zh_Hant', 'zh-hant-TW'], 'en'),
                (['zh-hant-HK', 'en'], ['en', 'ZH_HANT', 'zh'], None),
                (['es'], ['es-419', 'ES_mx'], 'fallback'),
                (['pt-br'], ['PT_BR', 'pt-BR'], None),
                ([], ['en'], 'fr'),
                (['de-de', 'de'], [], None),
                (['it-IT', 'EN-us'], ['en', 'en_US'], 'it'),
            ],
        ),
        _function(
            reconcile_feature_settings,
            "Merge a list of settings dictionaries in order, starting with an empty dictionary. All "
            "keys are strings. At any dictionary level, None deletes its key (or does nothing if absent). "
            "A dictionary value merges recursively with an existing dictionary at that key; otherwise "
            "merge it into a new empty dictionary, replacing any old value. Other values (strings, "
            "integers, booleans, and lists of scalars) replace the previous value wholesale. None inside "
            "a list is ordinary data. Keep empty dictionaries, and do not mutate any input.",
            [
                ([{'theme': 'light', 'nav': {'compact': False, 'pins': ['home']}},
                  {'nav': {'compact': True}, 'theme': 'dark'}],),
                ([],),
                ([{'extra': None, 'nested': {'absent': None}, 'empty': {}}],),
                ([{'a': {'old': 1, 'keep': 2}}, {'a': {'old': None}}],),
                ([{'a': {'stale': 1}}, {'a': 0}, {'a': {'fresh': 2}}],),
                ([{'a': {'k': 1}}, {'a': None}, {'a': {'r': 2}}],),
                ([{'flags': [1, 2], 'mode': True}, {'flags': [None, 3], 'mode': False}],),
                ([{'a': {'leaf': {'value': 1}}}, {'a': {'leaf': {}}},
                  {'a': {'leaf': {'value': None}}}],),
            ],
        ),
        _function(
            resolve_batch_outcomes,
            "Request IDs are strings. Each reply is an (ID, integer HTTP status, string payload) tuple, "
            "and replies are in arrival order. For each requested ID, choose its first reply with status "
            "200 through 299 inclusive; if none succeeded, choose its last reply. Return one "
            "(ID, status, payload) tuple per entry in request_ids, in the same order and with duplicates "
            "preserved. Use (ID, None, None) when no reply exists. Replies for IDs not requested do not "
            "produce output rows.",
            [
                (['b', 'a'], [('a', 200, 'alpha'), ('b', 404, 'missing')]),
                (['x', 'y', 'x'], [('x', 500, 'retry'), ('x', 299, 'first success'),
                                  ('x', 200, 'later success'), ('x', 503, 'later failure')]),
                (['a', 'b'], [('a', 199, 'pending'), ('b', 300, 'redirect'),
                              ('a', 300, 'redirect'), ('b', 200, '')]),
                ([], [('unused', 200, 'nothing')]),
                (['a', 'a', 'b'], []),
                (['x'], [('other', 200, 'ignore'), ('x', 429, 'slow'), ('x', 404, 'last')]),
                (['z'], [('z', 204, ''), ('z', 200, 'replacement')]),
            ],
        ),
        _function(
            allocate_receipt_discount,
            "Allocate an integer discount in cents across receipt lines. Line amounts are nonnegative "
            "integers in cents, and the discount is between zero and the sum of the amounts inclusive. "
            "Return one integer per line, in input order. First assign each line the floor of its exact "
            "proportional share (discount times line amount divided by total). Then give one cent each "
            "to as many lines as needed to exhaust the discount, largest fractional remainder first, "
            "breaking ties by earlier input position. If the total is zero, return zero for each line.",
            [
                ([100, 200, 300], 10),
                ([], 0),
                ([0, 0, 0], 0),
                ([50, 50, 50], 2),
                ([1, 3, 2], 2),
                ([0, 75, 0, 25], 100),
                ([10**18, 10**18 + 1, 0], 1),
                ([4, 0, 0, 6], 3),
            ],
        ),
        _function(
            route_topic_events,
            "Route message topics through an ordered list of (pattern, destination) pairs. Topics "
            "and patterns consist of nonempty dot-separated segments. Matching is case-sensitive. "
            "A literal segment matches itself, `*` matches exactly one segment, and `#` matches zero "
            "or more trailing segments. `#` is allowed only as the final pattern segment. Topics have "
            "no wildcards. Return one list of matching destinations per topic in input order. Within "
            "each list, use route order and include each destination only once, at its first matching route.",
            [
                ([('orders.*', 'ops'), ('orders.paid', 'billing')], ['orders.paid', 'orders.shipped']),
                ([('logs.#', 'storage'), ('logs.*', 'live')], ['logs', 'logs.app', 'logs.app.error']),
                ([('a.*.c', 'first'), ('a.#', 'second'), ('#', 'first')], ['a.b.c', 'a.c', 'x']),
                ([('x', 'EXACT'), ('#', 'all'), ('X', 'upper')], ['X', 'x', 'x.y', 'x']),
                ([('*.#', 'rooted'), ('*', 'single')], ['x', 'x.y.z']),
                ([], ['topic']),
                ([('#', 'all')], []),
            ],
        ),
        _function(
            collect_alert_page,
            "Each alert is an (integer ID, muted boolean) tuple, sorted by strictly increasing ID. "
            "Return up to limit unmuted alert IDs in input order, including only IDs strictly greater "
            "than after. If after is None, use no lower bound. The cursor need not be an existing ID. "
            "Muted alerts do not use a slot. The limit is a nonnegative integer.",
            [
                ([(10, False), (20, False), (30, False)], 10, 1),
                ([(10, False), (20, True), (30, True), (40, False), (50, False)], 10, 2),
                ([(1, True), (2, False), (3, False)], None, 1),
                ([(1, False), (4, False), (8, True)], 2, 5),
                ([(0, False), (1, False)], 0, 0),
                ([(0, True), (1, True)], None, 4),
                ([], None, 3),
                ([(0, False), (1, False)], 1, 5),
            ],
            bug=dedent('''
                candidates = [(alert_id, muted) for alert_id, muted in alerts
                              if after is None or alert_id > after]
                return [alert_id for alert_id, muted in candidates[:limit] if not muted]
            ''').strip(),
        ),
        _function(
            rename_metric_labels,
            "Return a new list of metric labels, applying a dictionary of old label to new label. "
            "Labels are strings. Apply renames simultaneously: look up each original label once, "
            "leave it unchanged if it is absent from renames, and do not look up its replacement. "
            "Preserve order and duplicate entries; different labels may have the same new label.",
            [
                (['requests', 'latency', 'errors'], {'requests': 'requests_total', 'errors': 'errors_total'}),
                (['old', 'new', 'live', 'old'], {'old': 'new', 'new': 'live'}),
                (['red', 'blue', 'red'], {'red': 'blue', 'blue': 'red'}),
                (['a', 'c', 'b'], {'b': 'a', 'a': 'c'}),
                (['x', 'y'], {'x': '', 'y': ''}),
                (['lonely'], {}),
                ([], {'unused': 'still-unused'}),
            ],
            bug=dedent('''
                result = list(labels)
                for old, new in renames.items():
                    result = [new if label == old else label for label in result]
                return result
            ''').strip(),
        ),
        _function(
            read_csv_column,
            "Return all values for a named column from a CSV string, in row order, as strings. Use "
            "ordinary comma-delimited CSV: double quotes can surround a field containing commas or "
            "line breaks, and two double quotes inside a quoted field represent one quote. Row endings "
            "are LF or CRLF, and embedded line breaks must be preserved as written. The first row is "
            "the header, with unique nonempty names matched exactly. The input is well formed with "
            "the same number of fields in every row. Preserve empty field values; return an empty "
            "list if there is no header, no matching column, or no data row.",
            [
                ('name,city\nAlex,Leeds\nMorgan,York', 'city'),
                ('id,note,status\r\n1,"a,b",open\r\n2,"a""b",closed\r\n', 'note'),
                ('id,note,label\r\n1,"line one\r\nline two",done\r\n2,,pending\r\n', 'note'),
                ('"first,last",city\n"Ng,Ada",Paris\n', 'first,last'),
                ('Name,note\nAda,\n', 'Name'),
                ('Name,note\nAda,\n', 'name'),
                ('id,note\r\n', 'note'),
                ('', 'name'),
            ],
            bug=dedent('''
                rows = [line.split(',') for line in text.splitlines()]
                if not rows or field not in rows[0]:
                    return []
                index = rows[0].index(field)
                return [row[index] for row in rows[1:]]
            ''').strip(),
        ),
        _function(
            keep_recent_device_events,
            "Events is a list of (device ID, message) tuples (both strings), in chronological order "
            "from oldest to newest. Keep up to the last per_device events for each device, then return "
            "the retained tuples in their original global order, not grouped by device. Treat equal "
            "tuples as separate events based on position. The limit per_device is a nonnegative integer; "
            "zero returns an empty list.",
            [
                ([('a', 'open'), ('a', 'update'), ('a', 'close')], 2),
                ([('a', '1'), ('b', '2'), ('a', '3'), ('b', '4'), ('a', '5')], 2),
                ([('a', 'old'), ('b', 'only'), ('a', 'new')], 1),
                ([('a', 'ping'), ('b', 'ping'), ('a', 'ping')], 4),
                ([('a', 'x'), ('a', 'x'), ('b', 'y')], 2),
                ([('a', 'x'), ('b', 'y')], 0),
                ([], 3),
            ],
            bug=dedent('''
                if per_device == 0:
                    return []
                by_device = {}
                for event in events:
                    by_device.setdefault(event[0], []).append(event)
                return [event for group in by_device.values() for event in group[-per_device:]]
            ''').strip(),
        ),
    ]
