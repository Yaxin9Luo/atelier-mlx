"""Bounded initialization. Never admit a client under memory pressure."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager

from .engine import Engine
from .protocol import CHAT, parse
from .telemetry import Monitor

MAX_SWAP_MIB = 512
SETTLE_SECONDS = 8


@contextmanager
def loaded_engine(spec, plan, make_engine, monitor=None, stop=None, *, swap_baseline=0, resources=None):
    """Warm the hybrid compute path privately, before attaching user caches."""
    mon = monitor if monitor is not None else Monitor({}, record=False)
    stop = stop if stop is not None else threading.Event()

    def guard():
        if stop.is_set() or mon.abort:
            raise RuntimeError("Startup interrupted by shutdown or memory guard")
        # Only pressure and swap are relevant to admission. Poll both on
        # every primer callback, including when a GPU sample is in flight.
        system = mon.pulse() or mon.refresh()
        level = system.get("pressure")
        swap = system.get("swap_mib")
        if mon.abort or level not in (1, 2) or (level == 2 and swap is None):
            raise RuntimeError("Unsafe or unknown memory conditions during startup")
        if swap is not None and swap - swap_baseline > MAX_SWAP_MIB:
            raise RuntimeError("Excessive swap activity during startup. Retry with more free memory")
        return level

    def load_check(done, layers):
        guard()
        with mon.lock:
            mon.info["loading"] = dict(done=done, layers=layers)

    if guard() != 1:
        raise RuntimeError("Memory pressure before model load. Retry when pressure is normal")
    start = time.monotonic()
    # Keep third-party engine factories and protocol fixtures on their
    # original two-argument interface.
    if getattr(make_engine, "__init__", None) is Engine.__init__:
        try:
            engine = make_engine(spec, plan, resources=resources, load_check=load_check)
        finally:
            with mon.lock:
                mon.info.pop("loading", None)
    else:
        engine = make_engine(spec, plan)
    try:
        loaded = time.monotonic()
        guard()
        if spec.vision:
            # Mapping the weights may leave macOS at warning until Metal actually
            # touches them. Prime only a tiny fixed turn, never a queued request.
            mon.state = "warming"
            turn = parse(
                CHAT,
                dict(
                    messages=[dict(role="user", content="Name three colors.")],
                    temperature=0,
                    max_tokens=min(6, plan.output),
                ),
                spec,
                plan,
                scope="startup",
            )
            try:
                engine.run(turn, update=lambda **_: guard())
            finally:
                engine.reset()
        warmed = time.monotonic()
        while guard() != 1:
            mon.state = "pressure"
            if time.monotonic() - warmed >= SETTLE_SECONDS:
                raise RuntimeError("Memory pressure did not clear after loading. Unloading model")
            stop.wait(0.25)
        mon.info["startup"] = dict(
            load_s=round(loaded - start, 3),
            warmup_s=round(warmed - loaded, 3) if spec.vision else 0,
            ready_s=round(time.monotonic() - start, 3),
        )
        yield engine
    finally:
        engine.close()
