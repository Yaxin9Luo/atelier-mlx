"""Read-only, low-overhead memory fences for the Metal worker.

The scheduler gets pressure from macOS, which can stay normal during a
swap-out burst. Observe BOTH signals. Never infer that all observed swap
traffic belongs to our process, and never manipulate another process.
"""

from __future__ import annotations

import collections
import ctypes as c
import functools
import os
import sys
import time
from typing import NamedTuple

from .config import MIB

WINDOW = 8.0
PAUSE = 128
UNLOAD = 512


class Reading(NamedTuple):
    pressure: int
    swapped: int  # cumulative swapout traffic in MiB, not occupied space
    reclaimable: int  # free + file-backed in MiB, only a planning estimate


@functools.cache
def _native():
    if sys.platform != "darwin":
        return None
    try:
        lib = c.CDLL("/usr/lib/libSystem.B.dylib")
        u32 = c.c_uint32
        lib.mach_host_self.argtypes = []
        lib.mach_host_self.restype = u32
        lib.host_statistics64.argtypes = [u32, c.c_int, c.POINTER(c.c_int32), c.POINTER(u32)]
        lib.host_statistics64.restype = c.c_int
        lib.sysctlbyname.argtypes = [
            c.c_char_p,
            c.c_void_p,
            c.POINTER(c.c_size_t),
            c.c_void_p,
            c.c_size_t,
        ]
        lib.sysctlbyname.restype = c.c_int
        # One host port per process. No port acquisition inside the polling loop.
        return lib, lib.mach_host_self(), os.sysconf("SC_PAGE_SIZE")
    except (OSError, AttributeError, ValueError):
        return None


def read_vm() -> Reading | None:
    probe = _native()
    if not probe:
        return None
    lib, host, page = probe
    # mach/host_info.h HOST_INFO_MAX and HOST_VM_INFO64. Use only the
    # revision-1 portion of mach/vm_statistics.h, in 32-bit words.
    words = (c.c_int32 * 1024)()
    n = c.c_uint32(len(words))
    if lib.host_statistics64(host, 4, words, c.byref(n)) or n.value < 36:
        return None
    level = c.c_uint32()
    length = c.c_size_t(c.sizeof(level))
    if lib.sysctlbyname(
        b"kern.memorystatus_vm_pressure_level", c.byref(level), c.byref(length), None, 0
    ) or length.value != c.sizeof(level):
        return None
    swapped = c.c_uint64.from_buffer(words, 30 * 4).value
    # XNU host.c includes speculative pages in free_count. vm_page_speculate
    # also adds them to the pageable external count. Match vm_stat's free
    # column before adding file-backed pages, or a read-ahead during loading
    # can credit the same physical memory twice.
    free, speculative, files = words[0], words[23], words[34]
    if min(free - speculative, speculative, files) < 0 or level.value not in (1, 2, 4):
        return None
    return Reading(level.value, swapped * page // MIB, (free - speculative + files) * page // MIB)


class Swaps:
    """Bounded sliding-window delta, ignoring swap already present at launch."""

    def __init__(self):
        self.samples = collections.deque(maxlen=128)

    def add(self, mib, now=None):
        now = time.monotonic() if now is None else now
        if self.samples and (mib < self.samples[-1][1] or now < self.samples[-1][0]):
            self.samples.clear()
        while self.samples and self.samples[0][0] < now - WINDOW:
            self.samples.popleft()
        self.samples.append((now, mib))
        return mib - self.samples[0][1]


class MemoryStop(RuntimeError):
    """Resource guard tripped. The caller must unload the model."""


class ReserveLost(MemoryStop):
    """An admitted turn lost the explicit reserve. Discard its partial work."""


class InsufficientRoom(RuntimeError):
    """A valid request can be retried. The active prefix is still intact."""

    def __init__(self, floor):
        super().__init__("Insufficient local memory for this request")
        self.floor = floor


def start_budget(spec):
    # Conservative floor for model load plus a short initial turn. Long
    # contexts and other apps can still consume the remaining headroom.
    return (spec.size + MIB - 1) // MIB + (2048 if spec.vision else 1024)


class WorkerGuard:
    """Also protect direct engine users where there is no HTTP watcher."""

    def __init__(self, spec):
        self.swaps = Swaps()
        self.next = 0
        sample = self.check()
        if sample and (sample.pressure != 1 or sample.reclaimable < start_budget(spec)):
            raise MemoryStop(
                f"Low headroom before load ({sample.reclaimable} MiB free + file-backed, "
                f"estimated floor {start_budget(spec)} MiB). Retry after other work finishes."
            )

    def check(self):
        now = time.monotonic()
        if now < self.next:
            return None
        self.next = now + 0.25
        sample = read_vm()
        if sample:
            if sample.pressure >= 4 or self.swaps.add(sample.swapped, now) >= UNLOAD:
                raise MemoryStop("Critical pressure or rapid swap-out. Unloading the model")
        return sample
