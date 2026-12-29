"""Locate bounded, literal source evidence in client-supplied tool results.

No instructions, reads or retrieval outside the current tool result. Only
positions can outlive this request. Later citations never enter the cut index.
"""

from __future__ import annotations

import re

# Never compile user-provided identifiers as patterns. Limit both ends of
# each scan so very long generated identifiers don't trigger quadratic work.
NAME = r"(?<![A-Za-z0-9_.])[_A-Za-z][_A-Za-z0-9.-]{1,95}(?![A-Za-z0-9_])"
WORD = re.compile(NAME)
BINDING = re.compile(NAME + r"""(?=["']?[ \t]{0,12}(?:=(?!=)|:(?![:=])|\())""")
SEPARATORS = re.compile(r"[_.-]+")
LOCATION = re.compile(
    r"(?<![\w./\\:@-])(?P<path>/?(?:[\w.-]{1,96}/){0,16}[\w.-]{1,96}\.[a-zA-Z0-9]{1,12})"
    r"""(?::|["'],[ \t]{1,4}line[ \t]{1,4})(?P<line>[1-9][0-9]{0,7})(?!\w)"""
)
NUMBERED = re.compile(r"(?m)^ {0,12}([1-9][0-9]{0,7})(?:\t|→)")


def opening(messages):
    text = ""
    for message in messages:
        if message["role"] != "system":
            if message["role"] == "user":
                text = message["content"]
            break
    if not isinstance(text, str):
        return ""
    if len(text) > 8192:
        text = text[:4096] + "\n" + text[-4096:]
    return text


def requested_lines(messages):
    """Only location literals in the opening user text can choose a line."""
    locations = []
    for match in LOCATION.finditer(opening(messages)):
        path = match["path"].removeprefix("./")
        if ".." in path.split("/") or "." in path.split("/"):
            continue
        pair = path, int(match["line"])
        if pair not in locations:
            locations.append(pair)
        if len(locations) == 8:
            break
    return locations


def _read_path(call):
    fn = call.get("function", {})
    if fn.get("name") != "Read":
        return ""
    path = fn.get("arguments", {}).get("file_path")
    if not isinstance(path, str) or len(path) > 4096:
        return ""
    path = path.removeprefix("./")
    if not path or any(p in ("", "..", ".") for p in path.removeprefix("/").split("/")):
        return ""
    return path


def first_read(messages, groups):
    """Return the first standalone numbered receipt small enough to inspect.

    Only inspect existing receipts. This is an old observation in the tool's
    original position, never a statement about the file's current contents.
    """
    for group in groups:
        if len(group) != 1:
            continue
        i = group.start
        text = messages[i]["content"]
        if not 512 < len(text) <= 8192:
            continue
        call = messages[i - 1]["tool_calls"][0]
        if not _read_path(call):
            continue
        offset = call["function"]["arguments"].get("offset", 1)
        line = NUMBERED.match(text)
        if type(offset) is int and offset >= 0 and line and int(line[1]) == max(1, offset):
            if len(text.encode()) <= 8192:
                return i
    return None


def early_lines(messages, groups, cut):
    """Predict one or two sparse bindings before an explicit citation.

    Abort on a gap or a dense file. Only a complete, short line outside
    the ordinary excerpt edges is useful. The later request chooses its
    own exact lines independently of this speculative view.
    """
    i = first_read(messages, groups[:-1])
    if i is None or i >= cut:
        return {}
    path = _read_path(messages[i - 1]["tool_calls"][0])
    for group in groups:
        if group.start <= i:
            continue
        for call in messages[group.start - 1]["tool_calls"]:
            other = _read_path(call)
            if other and (path == other or path.endswith("/" + other) or other.endswith("/" + path)):
                return {}
    text = messages[i]["content"]
    expected = int(NUMBERED.match(text)[1])
    spans = []
    start = 0
    while start < len(text):
        line = NUMBERED.match(text, start)
        if not line or int(line[1]) != expected:
            return {}
        end = text.find("\n", line.end())
        if end < 0:
            end = len(text)
        if start >= 144 and end <= len(text) - 128 and BINDING.search(text, line.end(), end):
            if end - start > 144 or len(spans) >= 2:
                return {}
            spans.append((start, end))
        start = end + 1
        expected += 1
    return {i: spans} if spans else {}


def _matches(path, filename):
    return path == filename or (
        not filename.startswith("/") and "/" in filename and path.endswith("/" + filename)
    )


def later_lines(messages, groups):
    """One unambiguous historical Read per reference from the latest user.

    A later or second read can represent a different file revision. Give
    up on that citation even if only one receipt has a matching line.
    """
    users = [i for i, msg in enumerate(messages) if msg["role"] == "user"]
    if len(users) < 2:
        return {}
    last = users[-1]
    requested = requested_lines(messages[last : last + 1])[:2]
    if not requested:
        return {}
    hits = {path: [] for path, _ in requested}
    for group in groups:
        calls = messages[group.start - 1]["tool_calls"]
        for i, call in zip(group, calls, strict=True):
            path = _read_path(call)
            for filename, refs in hits.items():
                if len(refs) < 2 and _matches(path, filename):
                    refs.append((i, call))
    result = {}
    for path, refs in hits.items():
        if len(refs) != 1:
            continue
        i, call = refs[0]
        if i >= last or i in groups[-1]:
            continue
        spans = source_lines(messages[i]["content"], call, [(p, n) for p, n in requested if p == path])
        if spans:
            result.setdefault(i, set()).update(spans)
    return result


def source_lines(text, call, locations):
    """Match local Read metadata and numbered output, never open a path.

    Require a contiguous sequence. In particular, an unnumbered partial read,
    a stale path, an error or a source line containing a second number cannot
    claim another location. Do not retain text or paths in the excerpt index.
    """
    path = _read_path(call)
    if not path or text.startswith("[tool_result is_error=true]"):
        return []
    offset = call["function"]["arguments"].get("offset", 1)
    if type(offset) is not int or offset < 0:
        return []
    wanted = {n for filename, n in locations if _matches(path, filename)}
    if not wanted:
        return []
    found = []
    pos, expected = 0, max(1, offset)
    # Stop as soon as the last requested line has passed. Very large inputs
    # must not turn a single requested position into an unbounded Python loop.
    for _ in range(min(8192, max(wanted) - expected + 1)):
        line = NUMBERED.match(text, pos)
        if not line or int(line[1]) != expected:
            break
        end = text.find("\n", line.end())
        if end == -1:
            end = len(text)
        if expected in wanted:
            found.append((pos, min(pos + 144, end)))
            if len(found) == 2:
                break
        pos = end + 1
        expected += 1
    return found


def requested_names(messages):
    """Prefer explicit identifiers, then short phrases like 'retry delay'."""
    text = opening(messages)
    names = {}
    prev = []
    for item in WORD.finditer(text):
        first, last = item.span()
        token = item.group().strip("_.-")
        key = SEPARATORS.sub("", token).lower()
        if len(key) < 2:
            prev.clear()
            continue
        quoted = (
            first
            and last < len(text)
            and text[first - 1] in ("'", '"', "`")
            and text[last] == text[first - 1]
        )
        if (
            quoted
            or key != token.lower()
            or token[1:] != token[1:].lower()
            or item.group().startswith("_")
        ):
            names[key] = 2
        # Only contiguous words are candidates. Numeric values, omitted
        # material and punctuation cannot connect two unrelated phrases.
        if prev and text[prev[-1][1] : first].strip(" \t"):
            prev.clear()
        phrase = key
        for word, _ in reversed(prev):
            phrase = word + phrase
            if 6 <= len(phrase) <= 96:
                names.setdefault(phrase, 1)
        prev = [] if item.group().endswith(".") else prev[-1:] + [(key, last)]
    return names


def evidence(text, start, end, names, occupied):
    """At most two distinct bindings, each a 144-character source range."""
    matches = {}
    for match in BINDING.finditer(text, start):
        raw = match.group()
        key = SEPARATORS.sub("", raw).lower()
        rank = names.get(key, 0)
        if not rank or (rank == 1 and key == raw):
            continue
        a, b = match.span()
        if a >= end or any(left <= a and b <= right for left, right in occupied):
            # The last binding is already inside the tail or a selected
            # result. Avoid adding an obsolete assignment for this name.
            matches.pop(key, None)
            continue
        left = max(start, a - 24)
        left = max(left, text.rfind("\n", left, a) + 1)
        right = min(left + 144, end)
        line_end = text.find("\n", b, right)
        # Prefer the last binding for a name, never turn it into a fact.
        matches[key] = (rank, a, left, right if line_end == -1 else line_end)
    return [(left, right) for _, _, left, right in sorted(matches.values(), reverse=True)[:2]]
