"""The journal schema is an allowlist. Never serialize a request or response."""

from __future__ import annotations

import collections
import datetime as dt
import fcntl
import math
import os
import re
import secrets
import subprocess
import threading
import time
from contextlib import contextmanager

from .config import MIB, home, load_json, pressure, private_dir, safe_name, save
from .protocol import PATHS

FIELDS = frozenset(
    """
id at seconds wait_s exact input reused common output prepare_s ttft_s visible_s decode_s decode_tps
step block images image_hits image_runs calls tool_results accepted proposed
peak_mib active_mib prefill_done status tools disk_hits disk_mib disk_saved disk_errors disk_s
requested_output headroom context_full excerpts compacted compact_round saved_tokens elided_bytes
cache_mib idle_mib idle_branches evictions hot_hit reclaimed_mib tool_anchor root_anchor fork_prefix
kv_mib recurrent_mib kv_capacity checkpoints park_saved_mib parked_prefix output_limit tool_rejected
pressure_step pressure_trim disk_parts disk_rows disk_base
""".split()
)
ENUMS = {
    "phase": {"queued", "prepare", "prefill", "decode", "done", "error", "cancelled"},
    "cache": {"cold", "append", "rewind", "no_match", "restore"},
    "route": PATHS,
    "scenario": {"cold", "repeat", "suffix", "control"},
    "mode": {"off", "low", "medium", "xhigh"},
}


def sanitize(row):
    out = {}
    for k, v in row.items():
        if k in FIELDS and type(v) in (float, int) and math.isfinite(v) and v >= 0:
            out[k] = v
        elif k in ENUMS and isinstance(v, str) and v in ENUMS[k]:
            out[k] = v
    return out


def sample():
    values = {"pressure": pressure()}
    if not values["pressure"]:
        return values
    try:
        raw = subprocess.check_output(
            ["/usr/sbin/ioreg", "-r", "-c", "AGXAccelerator", "-l"], stderr=subprocess.DEVNULL, timeout=1
        )
        for label, key in ((b"Device Utilization %", "gpu"), (b"Alloc system memory", "gpu_mib")):
            m = re.search(b'"' + label + b'"=(\\d+)', raw)
            if m:
                values[key] = int(m[1]) if key == "gpu" else round(int(m[1]) / MIB)
    except (OSError, subprocess.SubprocessError):
        pass
    # An unavailable GPU counter must not disable the swap guard.
    try:
        vm = subprocess.check_output(["/usr/bin/vm_stat"], timeout=1)
        pages = re.search(rb"Swapouts:\s*(\d+)", vm)
        if pages:
            values["swap_mib"] = int(pages[1]) * os.sysconf("SC_PAGE_SIZE") // MIB
    except (OSError, subprocess.SubprocessError):
        pass
    return values


@contextmanager
def timing_window(interval=1.0):
    """Detect transient system pressure without sampling on the token path."""
    first = sample()
    system = {}
    stop = threading.Event()
    peak = first["pressure"]
    unstable = peak != 1

    def poll():
        nonlocal peak, unstable
        while not stop.wait(interval):
            level = pressure()
            peak = max(peak, level)
            unstable |= level != 1

    watcher = threading.Thread(target=poll, name="atelier-bench-pressure", daemon=True)
    watcher.start()
    try:
        yield system
    finally:
        stop.set()
        watcher.join()
        last = sample()
        system["pressure"] = last["pressure"]
        system["peak_pressure"] = max(peak, last["pressure"])
        if "swap_mib" in first and "swap_mib" in last:
            system["swap_mib"] = last["swap_mib"] - first["swap_mib"]
        system["timing_unstable"] = unstable or last["pressure"] != 1 or system.get("swap_mib") != 0


@contextmanager
def device_lock():
    # Same private app directory, even when the checkout or model alias changes.
    folder = private_dir(home())
    with (folder / "device.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise ValueError("Another Atelier MLX process has the device") from e
        yield


def run_id():
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)


class Monitor:
    def __init__(self, info, record=True, limit=240):
        self.lock = threading.RLock()
        self.sample_lock = threading.Lock()
        self.current = None
        self.rows = collections.deque(maxlen=limit)
        self.total = 0
        self.info = {"schema": 1, "id": run_id(), "since": time.time(), **info}
        self.system = {"pressure": pressure()}
        self.waiting = 0
        self.state = "starting"
        self.file = home() / "runs" / (self.info["id"] + ".json") if record else None
        self.fault = False
        self.swap = None
        self.last_swap = None
        self.abort = False
        self.bad = 0

    @property
    def availability(self):
        with self.lock:
            if self.state == "ready":
                if self.abort:
                    return "stopping"
                if self.system.get("pressure") != 1:
                    return "pressure"
            return self.state

    def begin(self, job):
        with self.lock:
            self.total += 1
            now = time.monotonic()
            self.start = now
            self.current = dict(
                id=self.total,
                at=time.time(),
                phase="prepare",
                mode=job.turn.mode,
                route=job.route,
                tools=len(job.turn.tools),
                wait_s=round(now - job.queued, 4),
            )

    def progress(self, **stats):
        with self.lock:
            self.current.update(sanitize(stats))

    def finalize(self, code, **stats):
        with self.lock:
            self.current.update(sanitize(stats))
            self.current.update(status=code)
            if code != 200:
                self.current.update(
                    phase="cancelled" if code == 499 else "error",
                    seconds=round(time.monotonic() - self.start, 4),
                )
            self.rows.append(self.current)
            self.current = None
        self.persist()

    def snapshot(self):
        with self.lock:
            current = None
            if self.current:
                current = dict(self.current, seconds=round(time.monotonic() - self.start, 3))
            return dict(
                info=self.info,
                state=self.availability,
                waiting=self.waiting,
                current=current,
                rows=list(self.rows),
                system=self.system,
                total=self.total,
                record=self.file is not None,
                write_error=self.fault,
            )

    def persist(self):
        if self.file:
            try:
                save(self.file, self.snapshot())
            except (OSError, ValueError):
                self.fault = True

    def refresh(self, *, tick=False):
        # Startup also samples synchronously. Serialize the entire read/publish
        # pair so an older watcher sample cannot overwrite a newer ready check.
        with self.sample_lock:
            data = sample()
            if "swap_mib" in data:
                if self.swap is None:
                    self.swap = data["swap_mib"]
                data["swap_mib"] = max(0, data["swap_mib"] - self.swap)
                if tick:
                    if self.last_swap is not None:
                        data["swap_tick_mib"] = max(0, data["swap_mib"] - self.last_swap)
                    self.last_swap = data["swap_mib"]
            level = data.get("pressure", 0)
            with self.lock:
                self.system = data
                if level < 2:
                    self.bad = 0
                elif tick:
                    self.bad += 1
                if level >= 4 or (self.bad >= 3 and data.get("swap_mib", 0) > 3072):
                    self.abort = True
                return data

    def watch(self, stop):
        while not stop.is_set():
            self.refresh(tick=True)
            stop.wait(2 if self.current else 4)


def load_run(name):
    root = home() / "runs"
    if name == "latest":
        try:
            path = max(root.glob("*.json"), key=lambda x: x.stat().st_mtime_ns)
        except ValueError:
            raise ValueError("No recorded sessions yet. Try 'demo'.") from None
    else:
        path = root / (safe_name(name) + ".json")
    data = load_json(path)
    if data["info"]["schema"] != 1:
        raise ValueError("Unsupported session format")
    return dict(data, state="replay", current=None, waiting=0, rows=[sanitize(r) for r in data["rows"]])
