"""Persist an excerpt boundary only alongside an opt-in local SSD page.

The stamp covers the model and policy identity, page, project, exact source
prefix and number of completed cuts. No ranges or tool bytes are loaded from
storage. The current request supplies all text. Actual KV restore has its own
independent checks of token IDs, ancestry and tensor integrity.
"""

from __future__ import annotations

import hashlib
import json
import re

from .config import save
from .context import Cut, prefix_ids

NAME = re.compile(r"window-([0-9a-f]{64})\.json")
MAX_SIZE = 128


def markers(root):
    if not root.is_dir():
        return []
    return [p for p in root.iterdir() if NAME.fullmatch(p.name) and not p.is_symlink() and p.is_file()]


def path(page):
    return page.path.with_name(f"window-{page.uid}.json")


def size(page):
    p = path(page)
    return p.stat().st_size if not p.is_symlink() and p.is_file() else 0


def remove(page):
    p = path(page)
    if not p.is_symlink() and p.is_file():
        p.unlink(missing_ok=True)


def tag(identity, scope, uid, cut):
    fields = ["window-v1", identity, scope, uid, cut.end, cut.rounds]
    if cut.trim_end:
        fields[0] = "window-v2"
        fields.append(cut.trim_end)
    header = json.dumps(fields, separators=(",", ":"))
    return hashlib.sha256(header.encode() + b"\0" + cut.digest).hexdigest()


def write(page, identity, scope, cut):
    p = path(page)
    if p.is_symlink() or p.exists() or not page.path.is_file() or page.path.is_symlink():
        return False
    if not 1 <= cut.rounds <= cut.end <= 10_000_000 or not 0 <= cut.trim_end < cut.end:
        return False
    marker = [cut.end, cut.rounds, tag(identity, scope, page.uid, cut)]
    if cut.trim_end:
        marker.append(cut.trim_end)
    save(p, marker)
    return True


def restore(pages, identity, turn, ends):
    """Match one of the actual completed group ends, deepest first."""
    hints = []
    for page in pages:
        p = path(page)
        try:
            if p.is_symlink() or not p.is_file() or p.stat().st_size > MAX_SIZE:
                continue
            with p.open("rb") as f:
                raw = f.read(MAX_SIZE + 1)
            if len(raw) > MAX_SIZE:
                continue
            parsed = json.loads(raw)
            if not isinstance(parsed, list) or len(parsed) not in (3, 4):
                continue
            end, rounds, digest = parsed[:3]
            trim = parsed[3] if len(parsed) == 4 else 0
            if (
                type(end) is int
                and end in ends
                and type(trim) is int
                and (len(parsed) == 3 or 0 < trim < end and trim in ends)
                and type(rounds) is int
                and 1 <= rounds <= end
                and isinstance(digest, str)
                and len(digest) == 64
            ):
                hints.append((end, rounds, trim, page.uid, digest))
        except (OSError, ValueError, RecursionError):
            continue
    digests = prefix_ids(turn, {e for e, *_ in hints})
    for end, rounds, trim, uid, digest in sorted(hints, reverse=True):
        cut = Cut(end, digests[end], rounds, trim_end=trim)
        if tag(identity, turn.scope, uid, cut) == digest:
            return cut
    return None
