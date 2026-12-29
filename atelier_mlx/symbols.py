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


def requested_names(messages):
    """Prefer explicit identifiers, then short phrases like 'retry delay'."""
    text = ""
    for message in messages:
        if message["role"] != "system":
            if message["role"] == "user":
                text = message["content"]
            break
    if not isinstance(text, str):
        return {}
    if len(text) > 8192:
        text = text[:4096] + "\n" + text[-4096:]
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
