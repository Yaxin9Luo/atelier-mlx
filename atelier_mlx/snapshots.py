"""Optional bounded local checkpoints. Activation tensors are sensitive data.

This is a cold-start tier. It does not splice chunks or store a transcript.
Snapshots contain one *complete*, unpadded boundary per file. Loading into
new cache objects makes it safe to discard a bad entry and fall back to cold.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from array import array
from contextlib import contextmanager
from pathlib import Path

from .cache import state_position
from .config import MIB, home, private_dir
from .tune import key

PATTERN = re.compile(r"([0-9]{1,7})-([0-9a-f]{64})-([0-9a-f]{64})\.safetensors")


def files(root):
    if not root.is_dir():
        return []
    return [
        x for x in root.iterdir() if PATTERN.fullmatch(x.name) and x.is_file() and not x.is_symlink()
    ]


def checksum(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def namespace(spec, hardware, policy):
    # Full content identity, not just the much cheaper tuning fingerprint.
    h = hashlib.sha256(b"atelier-ssd-1")
    h.update(key(spec, hardware).encode())
    h.update(json.dumps(policy.public(), sort_keys=True).encode())
    for parent in filter(None, (spec.path, spec.draft)):
        for path in sorted(parent.iterdir()):
            if path.suffix in {".safetensors", ".json", ".jinja", ".txt"} and path.is_file():
                h.update(path.name.encode() + b"\0" + checksum(path).encode())
    return h.hexdigest()


def prefix_key(identity, scope, ids, anchors, n):
    h = hashlib.sha256(identity.encode() + b"\0" + scope.encode() + b"\0")
    h.update(n.to_bytes(8, "little"))
    h.update(array("I", ids[:n]).tobytes())
    for pos, digest in anchors:
        if pos < n:
            h.update(pos.to_bytes(8, "little") + digest)
    return h.hexdigest()


def pack(state, n):
    if state_position(state) != n:
        raise ValueError("Cache cursor and prefix length disagree")
    result = {}
    for i, c in enumerate(state):
        if hasattr(c, "offset"):
            raw = (*c.keys, *c.values) if hasattr(c, "bits") else (c.keys, c.values)
            tensors = tuple(x[:, :, :n, :] for x in raw)
        else:
            if c.left_padding is not None or c.lengths is not None:
                raise ValueError("Padded state is not reusable")
            tensors = c.cache
        for j, v in enumerate(tensors):
            if v is None:
                raise ValueError("Incomplete checkpoint")
            result[f"{i}.{j}"] = v
    return result


def unpack(tensors, state, n):
    count = 0
    for i, c in enumerate(state):
        if hasattr(c, "offset"):
            packed = hasattr(c, "bits")
            width = 3 if packed else 1
            parts = tuple(tensors[f"{i}.{j}"] for j in range(width * 2))
            k, v = parts[:width], parts[width:]
            if any(
                x.ndim != 4 or x.shape[0] != 1 or x.shape[2] != n or x.shape[:3] != k[0].shape[:3]
                for x in parts
            ) or any(a.shape != b.shape or a.dtype != b.dtype for a, b in zip(k, v, strict=True)):
                raise ValueError("Unexpected KV shape")
            if packed:
                if (
                    k[1].shape != k[2].shape
                    or k[0].shape[-1] * 32 != k[1].shape[-1] * c.group_size * c.bits
                ):
                    raise ValueError("Unexpected quantized KV group sizes")
                c.keys, c.values = k, v
            else:
                c.keys, c.values = k[0], v[0]
            c.offset = n
            count += len(parts)
        else:
            c.cache = [tensors[f"{i}.{j}"] for j in range(len(c.cache))]
            count += len(c.cache)
    if len(tensors) != count or state_position(state) != n:
        raise ValueError("Incomplete checkpoint file")
    return state


@contextmanager
def measured(stats):
    t = time.monotonic()
    try:
        yield
    except (KeyError, ValueError, OSError, RuntimeError, TypeError, IndexError):
        # Failure to read/write the cache is not an inference failure.
        stats["disk_errors"] = stats.get("disk_errors", 0) + 1
    finally:
        stats["disk_s"] = round(stats.get("disk_s", 0) + time.monotonic() - t, 5)


class Snapshots:
    def __init__(self, identity, mib):
        self.root = private_dir(private_dir(home()) / "snapshots")
        self.identity = identity
        self.limit = mib * MIB
        self._trim(0)

    def _trim(self, additional):
        ordered = sorted(files(self.root), key=lambda p: p.stat().st_mtime_ns)
        total = sum(p.stat().st_size for p in ordered)
        while ordered and (total + additional > self.limit or len(ordered) + bool(additional) > 24):
            p = ordered.pop(0)
            total -= p.stat().st_size
            p.unlink()

    def load(self, scope, ids, anchors, make_empty, stats):
        import mlx.core as mx

        with measured(stats):
            candidates = []
            for p in files(self.root):
                n, owner, digest = PATTERN.fullmatch(p.name).groups()
                n = int(n)
                if 0 < n < len(ids) and p.stat().st_size <= self.limit:
                    candidates.append((n, p, owner, digest))
            for n, p, owner, digest in sorted(candidates, reverse=True):
                if owner != prefix_key(self.identity, scope, ids, anchors, n):
                    continue
                if checksum(p) != digest:
                    stats["disk_errors"] = stats.get("disk_errors", 0) + 1
                    continue
                tensors = mx.load(str(p))
                mx.eval(list(tensors.values()))
                state = unpack(tensors, make_empty(), n)
                os.utime(p, None)
                stats.update(disk_hits=n, disk_mib=round(p.stat().st_size / MIB, 2))
                return n, state
        return None

    def write(self, scope, ids, anchors, n, state, stats):
        if n < 512 or n >= len(ids):
            return
        import mlx.core as mx

        with measured(stats):
            owner = prefix_key(self.identity, scope, ids, anchors, n)
            if any(
                p.name.startswith(f"{n}-{owner}-") and checksum(p) == PATTERN.fullmatch(p.name)[3]
                for p in files(self.root)
            ):
                return
            tensors = pack(state, n)
            if sum(t.nbytes for t in tensors.values()) > self.limit:
                return
            with tempfile.NamedTemporaryFile(dir=self.root, suffix=".safetensors", delete=False) as f:
                tmp = Path(f.name)
            try:
                mx.save_safetensors(str(tmp), tensors)
                tmp.chmod(0o600)
                size = tmp.stat().st_size
                if size <= self.limit:
                    digest = checksum(tmp)
                    self._trim(size)
                    os.replace(tmp, self.root / f"{n}-{owner}-{digest}.safetensors")
                    stats.update(disk_saved=round(size / MIB, 2))
            finally:
                tmp.unlink(missing_ok=True)
