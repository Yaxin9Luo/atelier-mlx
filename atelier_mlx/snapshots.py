"""Optional bounded local checkpoints. Activation tensors are sensitive data.

Cold prefixes are independent by default. An opt-in continuation records only
new attention rows plus the full recurrent state at its own exact boundary.
Every part must belong to one chain, including the numerical origin of the
attention rows. Never combine unrelated matching text or store a transcript.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
import weakref
from array import array
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from . import cursors
from .cache import capacity, save_linear, state_position
from .config import MIB, home, private_dir
from .memory import read_vm

PATTERN = re.compile(
    r"([0-9]{1,7})-([0-9a-f]{64})-([0-9a-f]{64})(?:-([0-9]{1,7})-([0-9a-f]{64}))?\.safetensors"
)
MAX_CHAIN = 8
MAX_FILES = 24
MIN_DISK_GAIN = 512  # avoid reading a large snapshot for a few trailing tokens
CACHE_ERRORS = (KeyError, ValueError, OSError, RuntimeError, TypeError, IndexError)


@dataclass(frozen=True)
class Page:
    path: Path
    end: int
    owner: str
    digest: str
    start: int
    parent: str

    @classmethod
    def read(cls, path):
        n, owner, digest, start, parent = PATTERN.fullmatch(path.name).groups()
        return cls(path, int(n), owner, digest, int(start or 0), parent or "")

    @property
    def uid(self):
        return hashlib.sha256(self.path.name.encode()).hexdigest()


def ancestry(leaf, index):
    chain = [leaf]
    while chain[-1].parent:
        child = chain[-1]
        parent = index.get(child.parent)
        if not parent or not 0 < parent.end == child.start < child.end or len(chain) >= MAX_CHAIN:
            raise ValueError("Incomplete or inconsistent snapshot chain")
        chain.append(parent)
    return tuple(reversed(chain))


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
    from .tune import key as model_key

    # Full content identity, not just the much cheaper tuning fingerprint.
    h = hashlib.sha256(b"atelier-ssd-1")
    h.update(model_key(spec, hardware).encode())
    h.update(json.dumps(policy.public(), sort_keys=True).encode())
    if getattr(policy, "keep_symbols", False):
        # Older releases rendered the same history without numbered Read
        # locations. Never restore their excerpt cursors into this renderer.
        h.update(b"numbered-read-v1")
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


def pack(state, n, start=0):
    cursor = state_position(state)
    # Only a stack consisting entirely of attention can choose an earlier
    # durable boundary by slicing. Recurrent checkpoints must be synchronous.
    if not 0 <= start < n <= cursor or (cursor != n and any(not hasattr(c, "offset") for c in state)):
        raise ValueError("Cache cursor and prefix length disagree")
    result = {}
    for i, c in enumerate(state):
        if hasattr(c, "offset"):
            raw = (*c.keys, *c.values) if hasattr(c, "bits") else (c.keys, c.values)
            tensors = tuple(x[:, :, start:n, :] for x in raw)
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
    except CACHE_ERRORS:
        # Failure to read/write the cache is not an inference failure.
        stats["disk_errors"] = stats.get("disk_errors", 0) + 1
    finally:
        stats["disk_s"] = round(stats.get("disk_s", 0) + time.monotonic() - t, 5)


def attention_layer(state):
    return next(c for c in state if hasattr(c, "offset"))


def _restore(chain, state, *, keep=(), retained=None, source=None, skip=0):
    """Rebuild KV in row order, keeping the requested recurrent boundaries."""
    import mlx.core as mx

    parts = {
        f"{i}.{j}": []
        for i, c in enumerate(state)
        if hasattr(c, "offset")
        for j in range(6 if hasattr(c, "bits") else 2)
    }
    if skip:
        # These views are read only. Concatenation builds a separate cache,
        # so a broken suffix cannot mutate the existing branch. GDN always
        # comes from the requested end, never from a slice of a live state.
        if not source or not 0 < skip < len(chain):
            raise ValueError("Invalid resident snapshot boundary")
        n = chain[skip - 1].end
        if n > state_position(source):
            raise ValueError("Short resident snapshot prefix")
        for i, layer in enumerate(source):
            if hasattr(layer, "offset"):
                raw = (
                    (*layer.keys, *layer.values)
                    if hasattr(layer, "bits")
                    else (layer.keys, layer.values)
                )
                for j, block in enumerate(raw):
                    parts[f"{i}.{j}"].append(block[:, :, :n, :])
        if any(len(xs) != 1 or xs[0].shape[2] != n for xs in parts.values()):
            raise ValueError("Incomplete resident KV")
    tensors = {}
    for page in chain[skip:]:
        # Released pages may have been replaced or corrupted since indexing.
        if page.path.is_symlink() or not page.path.is_file() or checksum(page.path) != page.digest:
            raise ValueError("Invalid snapshot payload")
        tensors = mx.load(str(page.path))
        if page.parent:
            link = tensors.pop("_origin")
            if (
                link.shape != (32,)
                or link.dtype != mx.uint8
                or bytes(link.tolist()).hex() != page.parent
            ):
                raise ValueError("Invalid snapshot dependency")
        if len(chain) == 1:
            break
        for key, columns in parts.items():
            block = tensors.pop(key)
            if block.ndim != 4 or block.shape[2] != page.end - page.start:
                raise ValueError("Unexpected row span")
            if columns and (
                block.dtype != columns[0].dtype
                or block.shape[:2] + block.shape[3:] != columns[0].shape[:2] + columns[0].shape[3:]
            ):
                raise ValueError("Incompatible KV storage")
            columns.append(block)
        # A client handoff may drop every message after the shared tools.
        # Only use a real ancestor of this exact byte-checked chain. Nothing
        # can be published into the active bank until the entire load passes.
        if page != chain[-1]:
            if page.end in keep and retained is not None:
                for i, layer in enumerate(state):
                    if not hasattr(layer, "offset"):
                        layer.cache = [tensors[f"{i}.{j}"] for j in range(len(layer.cache))]
                        mx.eval(layer.cache)
                retained[page.end] = save_linear(state)
            tensors.clear()
    if len(chain) > 1:
        for key, columns in parts.items():
            tensors[key] = mx.concatenate(columns, axis=2)
            mx.eval(tensors[key])
            columns.clear()
    mx.eval(list(tensors.values()))
    unpack(tensors, state, chain[-1].end)
    if retained:
        current = save_linear(state)
        for saved in retained.values():
            for (_, old, _, _), (_, live, _, _) in zip(saved, current, strict=True):
                if any(a.shape != b.shape or a.dtype != b.dtype for a, b in zip(old, live, strict=True)):
                    raise ValueError("Invalid ancestor checkpoint")
    return state


class Snapshots:
    def __init__(self, identity, mib, *, interval=0):
        if type(interval) is not int or interval and not 512 <= interval <= 65536:
            raise ValueError("Checkpoint interval must be zero or 512–65536 positions")
        self.root = private_dir(private_dir(home()) / "snapshots")
        self.identity = (
            identity if not interval else hashlib.sha256(("segments-1:" + identity).encode()).hexdigest()
        )
        self.limit = mib * MIB
        self.interval = interval
        # Identity of the live attention layer, not text alone, proves that
        # later rows actually extended a particular snapshot. Weak ownership
        # prevents a cold cache from pinning the model or an evicted branch.
        self.origins = weakref.WeakKeyDictionary()
        self.written_page = None
        # Restore hashes every payload read from disk. A verified live
        # ancestor can supply KV directly while its file remains unchanged.
        self.verified = {}
        pages = {Page.read(p).uid for p in files(self.root)}
        for marker in cursors.markers(self.root):
            if cursors.NAME.fullmatch(marker.name)[1] not in pages:
                marker.unlink(missing_ok=True)
        self._trim(0)

    def resume_cut(self, turn, ends):
        try:
            pages = [Page.read(p) for p in files(self.root)][:MAX_FILES]
            return cursors.restore(pages, self.identity, turn, ends)
        except CACHE_ERRORS:
            return None

    def remember_cut(self, scope, cut, stats):
        """Publish only after success, alongside this request's latest write."""
        page = self.written_page
        if (
            not page
            or not stats.get("disk_rows")
            or page.end != stats["disk_rows"] + stats.get("disk_base", 0)
        ):
            return
        with measured(stats):
            used = sum(p.stat().st_size for p in files(self.root) + cursors.markers(self.root))
            if used + cursors.MAX_SIZE <= self.limit and cursors.write(page, self.identity, scope, cut):
                stats["disk_cut_saved"] = 1

    @staticmethod
    def _stamp(p):
        s = p.path.stat()
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    def _intact(self, chain, index):
        for p in chain:
            if p.uid not in index:
                return False
            stamp = self._stamp(p)
            if self.verified.get(p.uid) != stamp:
                if checksum(p.path) != p.digest or self._stamp(p) != stamp:
                    return False
                self.verified[p.uid] = stamp
        return True

    def _trim(self, additional, protect=()):
        ordered = sorted(
            (Page.read(p) for p in files(self.root)), key=lambda p: p.path.stat().st_mtime_ns
        )
        total = sum(p.path.stat().st_size + cursors.size(p) for p in ordered)
        while ordered and (
            total + additional > self.limit or len(ordered) + bool(additional) > MAX_FILES
        ):
            parents = {p.parent for p in ordered}
            victim = next((p for p in ordered if p.uid not in parents and p not in protect), None)
            if not victim:
                raise ValueError("No room for snapshot chain")
            ordered.remove(victim)
            total -= victim.path.stat().st_size + cursors.size(victim)
            cursors.remove(victim)
            victim.path.unlink()

    def _shared(self, chain, live, source, keep, marks):
        """Count complete parent pages held by this exact attention stack.

        Matching token IDs alone are insufficient. The active chain must
        have written or restored these same pages, and survived all edits.
        """
        if not self.interval or not source or not live or len(chain) < 2:
            return 0
        owners = self.origins.get(attention_layer(source), ())
        limit = min(live, state_position(source))
        skip = 0
        for page, owner in zip(chain[:-1], owners, strict=False):
            if (
                page != owner
                or page.end > limit
                or (page.end in keep and (not marks or page.end not in marks))
                or self.verified.get(page.uid) != self._stamp(page)
            ):
                break
            skip += 1
        return skip

    def load(
        self,
        scope,
        ids,
        anchors,
        make_empty,
        stats,
        *,
        resident=None,
        root=None,
        tool=None,
        retained=None,
        source=None,
        marks=None,
    ):
        """Prefer a substantially deeper exact prefix to a shorter resident fork.

        Keep the live state until the disk chain passes validation. A corrupt
        leaf or insufficient headroom must not displace a usable RAM prefix.
        """
        self.written_page = None
        # On an exact retry, preserve both upcoming log changes in the same
        # two RAM slots as cold prefill. The earlier mark alone can be too
        # close to the later one to qualify for a subsequent SSD read.
        keep = ()
        if retained is not None and root:
            keep = (root, tool) if tool and root < tool and not anchors else (root,)
        minimum = 1 if resident is None else resident + MIN_DISK_GAIN
        if len(ids) <= minimum:
            return None
        with measured(stats):
            index = {}
            keys = {}
            parents = set()
            for p in files(self.root):
                page = Page.read(p)
                if page.parent:
                    parents.add(page.parent)
                if not 0 < page.end < len(ids) or p.stat().st_size > self.limit:
                    continue
                if page.end not in keys:
                    keys[page.end] = prefix_key(self.identity, scope, ids, anchors, page.end)
                if page.owner == keys[page.end]:
                    index[page.uid] = page
            for page in sorted(index.values(), key=lambda p: p.end, reverse=True):
                if page.end < minimum:
                    break
                try:
                    chain = ancestry(page, index)
                    stamps = [self._stamp(c) for c in chain]
                    size = sum(s[2] for s in stamps)
                    if size > self.limit:
                        continue
                    skip = self._shared(chain, resident, source, keep, marks)
                    avoided = sum(s[2] for s in stamps[:skip])
                    vm = read_vm()
                    # Account for loaded parts plus contiguous destinations.
                    # Their peak overlaps the old branch until validation ends.
                    floor = 1536 + (2 * size - avoided + MIB - 1) // MIB
                    if (vm is None and resident is not None) or (
                        vm and (vm.pressure != 1 or vm.reclaimable < floor)
                    ):
                        stats["disk_skips"] = stats.get("disk_skips", 0) + 1
                        continue
                    pins = {c.end: marks[c.end] for c in chain[:skip] if c.end in keep}
                    state = _restore(
                        chain,
                        make_empty(),
                        keep=keep,
                        retained=pins,
                        source=source,
                        skip=skip,
                    )
                    for part, before in zip(chain, stamps, strict=True):
                        if self._stamp(part) != before or part.path.is_symlink():
                            raise ValueError("Snapshot changed during restore")
                    # Only leaves are eviction candidates. Leave parent stamps
                    # intact for a subsequent return from a sibling branch.
                    if page.uid not in parents:
                        os.utime(page.path, None, follow_symlinks=False)
                    if self.interval:
                        self.verified = {k: v for k, v in self.verified.items() if k in parents}
                        self.verified.update(
                            (c.uid, s) for c, s in zip(chain, stamps, strict=True) if c.uid in parents
                        )
                        self.origins[attention_layer(state)] = chain
                    stats.update(
                        disk_hits=page.end,
                        disk_mib=round((size - avoided) / MIB, 2),
                        disk_parts=len(chain),
                    )
                    if skip:
                        stats.update(
                            disk_live=chain[skip - 1].end,
                            disk_avoided_mib=round(avoided / MIB, 2),
                            disk_skipped_parts=skip,
                        )
                    if resident is not None:
                        stats["disk_delta"] = page.end - resident
                    if retained is not None and pins:
                        retained.update(pins)
                        if root in pins:
                            stats["disk_root_hit"] = root
                        if tool in pins and tool != root:
                            stats["disk_tool_hit"] = tool
                    return page.end, state
                except CACHE_ERRORS:
                    # A corrupt leaf must not hide a usable ancestor.
                    # A post-load file change must release its new destination
                    # before trying to materialize another chain.
                    state = pins = None
                    stats["disk_errors"] = stats.get("disk_errors", 0) + 1
        return None

    def rewind(self, state, matched):
        """Forget dependents invalidated by an edit before any KV overwrite."""
        if self.interval:
            layer = attention_layer(state)
            if layer in self.origins:
                self.origins[layer] = tuple(p for p in self.origins[layer] if p.end <= matched)

    def write_root(self, scope, ids, n, end, state, stats, *, following=1):
        """Split a segmented prefill only if all planned checkpoints can fit.

        A possible second cut may subdivide one large eligible write.
        Reserve the fixed cost of every recurrent snapshot before splitting.
        """
        if not self.interval or n < MIN_DISK_GAIN or end - n < self.interval:
            return
        chain = self.origins.get(attention_layer(state), ())
        if chain and not self._eligible(chain[-1], n, stats):
            return
        depth = len(chain) + 1 + following
        if depth > MAX_CHAIN:
            return
        slope = sum(c.nbytes // capacity(c) for c in state if hasattr(c, "offset"))
        fixed = sum(x.nbytes for _, buf, _, _ in save_linear(state) for x in buf if x is not None)
        if self.limit < end * slope + depth * (fixed + 65536):
            return
        vm = read_vm()
        if not vm or vm.pressure != 1 or vm.reclaimable < 1536 + (n * slope + fixed) // MIB:
            stats["disk_skips"] = stats.get("disk_skips", 0) + 1
            return
        self.write(scope, ids, [], n, state, stats)
        if self.written_page and self.written_page.end == n:
            stats["disk_root_saved"] = n
            if following == 2:
                stats["disk_trim_saved"] = n

    def _eligible(self, parent, n, stats):
        # Only subdivide a new segment within *this same request*. A page
        # restored or held over from an earlier one must meet the interval.
        split = parent is self.written_page and parent.end == stats.get("disk_trim_saved")
        return n > parent.end and (n - parent.end >= self.interval or split)

    def write(self, scope, ids, anchors, n, state, stats):
        if n < 512 or n >= len(ids):
            return
        import mlx.core as mx

        layer = attention_layer(state)
        chain = self.origins.get(layer, ()) if self.interval else ()
        if chain and not self._eligible(chain[-1], n, stats):
            return
        with measured(stats):
            owner = prefix_key(self.identity, scope, ids, anchors, n)
            pages = [Page.read(p) for p in files(self.root)]
            index = {p.uid: p for p in pages}
            self.verified = {k: v for k, v in self.verified.items() if k in index}
            for p in pages:
                if p.owner != owner or p.end != n:
                    continue
                try:
                    existing = ancestry(p, index)
                except ValueError:
                    continue
                if self._intact(existing, index) and all(
                    a.owner == prefix_key(self.identity, scope, ids, anchors, a.end) for a in existing
                ):
                    return
            # A dropped RAM branch can no longer prove byte-level origin.
            # Do not link by token ID alone. Consolidate periodically to keep
            # restart latency and dependency depth bounded.
            if chain and (
                len(chain) >= MAX_CHAIN
                or not self._intact(chain, index)
                or chain[-1].owner != prefix_key(self.identity, scope, ids, anchors, chain[-1].end)
            ):
                chain = ()
            start = chain[-1].end if chain else 0
            tensors = pack(state, n, start)
            protected = sum(p.path.stat().st_size + cursors.size(p) for p in chain)
            payload = sum(v.nbytes for v in tensors.values())
            if chain and protected + payload + 65536 > self.limit:
                tensors = pack(state, n)
                start, chain, protected = 0, (), 0
                payload = sum(v.nbytes for v in tensors.values())
            if payload > self.limit:
                return
            suffix = ""
            if chain:
                parent = chain[-1].uid
                tensors["_origin"] = mx.array(list(bytes.fromhex(parent)), dtype=mx.uint8)
                suffix = f"-{start}-{parent}"
            with tempfile.NamedTemporaryFile(dir=self.root, suffix=".safetensors", delete=False) as f:
                tmp = Path(f.name)
            try:
                mx.save_safetensors(str(tmp), tensors)
                tmp.chmod(0o600)
                size = tmp.stat().st_size
                if size + protected <= self.limit:
                    digest = checksum(tmp)
                    self._trim(size, protect=chain)
                    final = self.root / f"{n}-{owner}-{digest}{suffix}.safetensors"
                    os.replace(tmp, final)
                    self.written_page = Page.read(final)
                    if self.interval:
                        page = self.written_page
                        self.verified[page.uid] = self._stamp(page)
                        self.origins[layer] = (*chain, page)
                    stats.update(
                        disk_saved=round(stats.get("disk_saved", 0) + size / MIB, 2),
                        disk_rows=n - start,
                        disk_base=start,
                    )
            finally:
                tmp.unlink(missing_ok=True)
