"""Locate bounded, literal source evidence for names in an opening request.

No instructions, reads or retrieval outside the current tool result. Only
positions can outlive this request. Later turns cannot change an earlier cut.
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


def source_lines(text, call, locations):
    """Match local Read metadata and numbered output, never open a path.

    Require a contiguous sequence. In particular, an unnumbered partial read,
    a stale path, an error or a source line containing a second number cannot
    claim another location. Do not retain text or paths in the excerpt index.
    """
    fn = call.get("function", {})
    if fn.get("name") != "Read" or text.startswith("[tool_result is_error=true]"):
        return []
    args = fn.get("arguments", {})
    path = args.get("file_path")
    offset = args.get("offset", 1)
    if not isinstance(path, str) or len(path) > 4096 or type(offset) is not int or offset < 0:
        return []
    path = path.removeprefix("./")
    if not path or any(p in ("", "..", ".") for p in path.removeprefix("/").split("/")):
        return []
    wanted = {
        n
        for filename, n in locations
        if path == filename
        or (not filename.startswith("/") and "/" in filename and path.endswith("/" + filename))
    }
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
