"""Loopback gateway. The main thread alone owns the accelerator."""

from __future__ import annotations

import contextlib
import dataclasses
import gzip
import hmac
import http.server
import io
import json
import os
import queue
import secrets
import select
import socket
import sys
import threading
import time
import zlib
from collections import OrderedDict
from pathlib import Path

from .capacity import estimate, request_budget, wake_budget
from .config import MIB, home, private_dir, save
from .context import preview_budget
from .engine import Counter, Engine, WakeInput
from .memory import PAUSE, InsufficientRoom, MemoryStop, ReserveLost, read_vm
from .protocol import (
    COUNT,
    MAX_BODY,
    MESSAGE,
    PATHS,
    ContextFull,
    Invalid,
    Turn,
    compact,
    parse,
    strict_json,
)
from .startup import WakeDeferred, loaded_engine
from .telemetry import Monitor
from .wire import Wire, error_body

ASSETS = Path(__file__).with_name("static")
ADMIT = {"ready", "unloading", "standby", "reloading"}
PARK_AFTER_REQUEST = object()
FILE_TYPES = {
    "/": ("index.html", "text/html"),
    "/app.css": ("app.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/mark.svg": ("mark.svg", "image/svg+xml"),
}


@dataclasses.dataclass(eq=False)
class Job:
    turn: Turn
    route: str
    queued: float = dataclasses.field(default_factory=time.monotonic)
    events: queue.Queue = dataclasses.field(default_factory=lambda: queue.Queue(128))
    cancel: threading.Event = dataclasses.field(default_factory=threading.Event)
    short_count: bool = False
    wake: WakeInput | None = dataclasses.field(default=None, repr=False)
    failed_tool_limit: bool = False

    def send(self, kind, data):
        if self.cancel.is_set():
            raise ConnectionAbortedError()
        try:
            self.events.put((kind, data), timeout=2)
        except queue.Full:
            self.cancel.set()
            raise ConnectionAbortedError() from None


class WaitLane:
    """Bounded, non-blocking FIFO with identity-based withdrawal.

    The gateway takes the monitor lock across admission, removal and updates
    to the visible counts. One disconnected client never cancels an equal
    request from another connection.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.jobs = OrderedDict()

    def full(self):
        return len(self.jobs) >= self.capacity

    def qsize(self):
        return len(self.jobs)

    def empty(self):
        return not self.jobs


class Gateway:
    def __init__(
        self,
        spec,
        policy,
        hw,
        *,
        mode="off",
        capacity=3,
        record=True,
        idle=0,
        tuned=False,
        cache_idle=0,
        standby_after=0,
        start_standby=False,
        reserve_mib=0,
        max_identical_rounds=0,
        max_failed_rounds=0,
    ):
        if type(max_identical_rounds) is not int or (
            max_identical_rounds != 0 and not 2 <= max_identical_rounds <= 64
        ):
            raise ValueError("Use 0 to disable repeated tool stops, or choose 2 to 64 rounds")
        self.max_identical_rounds = max_identical_rounds
        if type(max_failed_rounds) is not int or (
            max_failed_rounds != 0 and not 2 <= max_failed_rounds <= 64
        ):
            raise ValueError("Use 0 to disable failed tool stops, or choose 2 to 64 rounds")
        self.max_failed_rounds = max_failed_rounds
        if type(reserve_mib) is not int or reserve_mib < 0:
            raise ValueError("Invalid memory reserve")
        wake_floor = reserve_mib + wake_budget(spec, policy, 2)
        if reserve_mib and wake_floor * MIB > hw.memory:
            raise ValueError("The reserve and minimum model wake exceed physical memory")
        self.reserve_mib = reserve_mib
        self._short_since = None
        self.spec = spec
        self.policy = policy
        self.mode = mode
        self.queue = WaitLane(capacity)
        # A budget probe should not spend minutes behind an unrelated decode.
        # One bounded slot, drained on the *same* worker between chunks/tokens.
        # No second model, tokenizer, or concurrent accelerator access.
        self.probes = WaitLane(1)
        self.pending = threading.Event()
        self.probe_after = 0.0
        self.token = secrets.token_urlsafe(32)
        self.idle = idle
        self.cache_idle = cache_idle
        self.standby_after = standby_after
        self.start_standby = start_standby
        self.last_inference = None
        self.stopping = threading.Event()
        self.monitor = Monitor(
            dict(
                model=spec.public(),
                policy=policy.public(),
                budget=estimate(spec, policy),
                hardware=hw.public(),
                mode=mode,
                capacity=capacity,
                tuned=tuned,
                cache_idle=cache_idle,
                standby_after=standby_after,
                start_standby=start_standby,
                reserve_mib=reserve_mib,
                max_identical_rounds=max_identical_rounds,
                max_failed_rounds=max_failed_rounds,
                wake_floor_mib=wake_floor,
            ),
            record,
        )
        self.started = time.monotonic()
        self.last = self.started
        self.snapshots = None

    @property
    def availability(self):
        if self.stopping.is_set():
            return "stopping"
        state = self.monitor.availability
        if state in ADMIT and self.queue.full():
            return "busy"
        if state == "standby":
            # Readiness means we can accept a generation. CPU counts keep
            # working when only the weight budget is short. Recheck the
            # live memory sample in await_generation before actually loading.
            free = self.monitor.system.get("reclaimable_mib")
            if free is not None and free < self.monitor.info["wake_floor_mib"]:
                return "headroom"
        return state

    def _idle_expired(self):
        if not self.idle or time.monotonic() - self.last < self.idle:
            return False
        with self.monitor.lock:
            # Never acknowledge a submit between checking both lanes and
            # marking the endpoint as stopping.
            if not self.queue.empty() or not self.probes.empty():
                return False
            self.stopping.set()
            return True

    def _lane(self, job):
        if job.route == COUNT and job.short_count and not job.turn.images:
            return self.probes
        return self.queue

    def _waiting(self):
        self.monitor.waiting = self.queue.qsize()
        self.monitor.info["waiting_probes"] = self.probes.qsize()

    def submit(self, job):
        with self.monitor.lock:
            if (
                self.max_failed_rounds
                and job.route == MESSAGE
                and job.turn.failed_rounds >= self.max_failed_rounds
            ):
                job.failed_tool_limit = True
                info = self.monitor.info
                info["failed_refusals"] = info.get("failed_refusals", 0) + 1
                return 422
            # Stateless and opt-in. Never start another decode or wake a
            # model for this exact suffix. A count probe is always allowed.
            if (
                self.max_identical_rounds
                and job.route != COUNT
                and job.turn.identical_rounds >= self.max_identical_rounds
            ):
                info = self.monitor.info
                info["repeat_refusals"] = info.get("repeat_refusals", 0) + 1
                return 422
            state = "stopping" if self.stopping.is_set() else self.monitor.availability
            if state not in ADMIT:
                return 429 if state == "pressure" else 503
            lane = self._lane(job)
            if lane.full():
                return 429
            lane.jobs[job] = None
            self._waiting()
            self.pending.set()
            return 200

    def disconnect(self, job):
        job.cancel.set()
        with self.monitor.lock:
            lane = self._lane(job)
            if job in lane.jobs:
                del lane.jobs[job]
                self._waiting()
                info = self.monitor.info
                info["queue_withdrawals"] = info.get("queue_withdrawals", 0) + 1

    def take(self, lane):
        with self.monitor.lock:
            if lane.empty():
                return None
            job, _ = lane.jobs.popitem(last=False)
            self._waiting()
            return job

    def service_probe(self, engine):
        job = self.take(self.probes)
        if job is None:
            return
        started = time.monotonic()
        try:
            with contextlib.suppress(ConnectionAbortedError):
                self.execute(engine, job)
        finally:
            self.last = time.monotonic()
            # Do not let a stream of large counts starve generation.
            self.probe_after = self.last + max(0.1, 9 * (self.last - started))

    def execute(self, engine, job):
        mon = self.monitor
        if job.cancel.is_set():
            return
        if mon.backoff:
            job.send("error", 429)
            return
        if job.route == COUNT:
            try:
                metrics = {}
                kwargs = (
                    {"stats": metrics}
                    if job.turn.preflight and isinstance(engine, (Engine, Counter))
                    else {}
                )
                n = engine.prepare(job.turn, count=True, **kwargs)
                reply = dict(input_tokens=n)
                if job.turn.preflight:
                    reply["atelier"] = preview_budget(job.turn, n, self.policy, self.spec, stats=metrics)
                    if isinstance(engine, Counter) and reply["atelier"]["fits"]:
                        memory = read_vm()
                        floor = self.reserve_mib + wake_budget(self.spec, self.policy, n + job.turn.cap)
                        reply["atelier"]["wake"] = dict(
                            minimum_mib=floor,
                            estimated_room=bool(
                                memory and memory.pressure == 1 and memory.reclaimable >= floor
                            ),
                        )
                    elif self.reserve_mib and reply["atelier"]["fits"]:
                        # A count can arrive inside a different decode. Never
                        # inspect the current prompt or assume a cache hit.
                        memory = read_vm()
                        floor = self.reserve_mib + request_budget(
                            self.spec, self.policy, n + job.turn.cap
                        )
                        reply["atelier"]["resident"] = dict(
                            fresh_mib=floor,
                            reserve_mib=self.reserve_mib,
                            estimated_room=bool(
                                memory and memory.pressure == 1 and memory.reclaimable >= floor
                            ),
                        )
                if isinstance(engine, Counter):
                    mon.info["standby_counts"] = mon.info.get("standby_counts", 0) + 1
                job.send("count", reply)
            except ContextFull:
                job.send("overflow", 400)
            except Invalid:
                job.send("error", 400)
            except MemoryError:
                self.stopping.set()
                job.send("error", 503)
            return
        mon.begin(job)
        header = False
        reduced = False

        def progress(**metrics):
            nonlocal header, reduced
            if self.stopping.is_set() or job.cancel.is_set():
                raise ConnectionAbortedError()
            if mon.abort:
                raise MemoryStop()
            if (
                not reduced
                and metrics.get("phase") in ("prefill", "decode")
                and (mon.backoff or mon.system.get("swap_tick_mib", 0) >= 256)
            ):
                reduced = True
                released = engine.trim_working_set()
                metrics["pressure_trim"] = 1
                mon.info["pressure_evicted_mib"] = round(
                    mon.info.get("pressure_evicted_mib", 0) + released / 1048576, 2
                )
            mon.progress(**metrics)
            if job.turn.stream and not header and "input" in metrics:
                job.send("start", metrics["input"])
                header = True
            if (
                self.pending.is_set()
                and time.monotonic() >= self.probe_after
                and not self.probes.empty()
            ):
                self.service_probe(engine)

        def emit(segment):
            if job.turn.stream:
                job.send("text", segment)

        try:
            if job.wake is not None and isinstance(engine, Engine):
                result = engine.run(job.turn, update=progress, emit=emit, wake=job.wake)
            else:
                result = engine.run(job.turn, update=progress, emit=emit)
        except ContextFull:
            mon.finalize(400, context_full=1)
            with contextlib.suppress(ConnectionAbortedError):
                job.send("overflow", 400)
        except InsufficientRoom as exc:
            # The admission check precedes all cache mutation and streaming.
            # Preserve the active session so a smaller retry can still hit.
            mon.info["room_refusals"] = mon.info.get("room_refusals", 0) + 1
            mon.finalize(429, memory_refused=1, request_floor_mib=exc.floor)
            with contextlib.suppress(ConnectionAbortedError):
                job.send("error", 429)
        except ReserveLost:
            # The model already had to discard the interrupted turn. Unlike
            # a pre-admission refusal, do not keep the weights resident.
            park = bool(self.start_standby or self.standby_after) and not mon.abort
            code = 429 if park else 503
            with mon.lock:
                mon.info["reserve_interruptions"] = mon.info.get("reserve_interruptions", 0) + 1
                if park:
                    mon.state = "unloading"
                    mon.info["last_park"] = "reserve"
                else:
                    self.stopping.set()
            mon.finalize(code, reserve_lost=1)
            with contextlib.suppress(ConnectionAbortedError):
                job.send("error", code)
            if park:
                return PARK_AFTER_REQUEST
        except ConnectionAbortedError:
            # Only a validated input prefix can outlive this aborted stream.
            # Standalone fixture backends may only have reset().
            if not isinstance(engine, Engine):
                engine.reset()
            else:
                mon.info["resident"] = engine.residency()
                if engine.retained_input:
                    self.last_inference = time.monotonic()
                    mon.progress(retained_input=engine.retained_input)
            mon.finalize(499)
        except Exception as exc:
            engine.reset()
            if isinstance(engine, Engine):
                mon.info["resident"] = engine.residency()
            code = (
                400
                if isinstance(exc, Invalid)
                else (503 if isinstance(exc, (MemoryStop, MemoryError)) else 500)
            )
            mon.finalize(code)
            print("Local request failed:", type(exc).__name__, file=sys.stderr, flush=True)
            with contextlib.suppress(ConnectionAbortedError):
                job.send("error", code)
            if code == 503:
                self.stopping.set()
        else:
            if isinstance(engine, Engine):
                mon.info["resident"] = engine.residency()
            # Count probes, rejections and cancelled jobs cannot keep an
            # otherwise unused private prefix resident indefinitely.
            self.last_inference = time.monotonic()
            mon.finalize(200, **result.stats)
            job.send("result", result)

    def work(self, make_engine=Engine):
        mon = self.monitor
        counter = None
        try:
            stamp = self._model_stamp() if self.start_standby or self.standby_after else None
            if self.reserve_mib and not self.start_standby:
                memory = read_vm()
                if not memory or memory.pressure != 1 or memory.reclaimable < mon.info["wake_floor_mib"]:
                    raise MemoryStop("Too little memory to load with this reserve. Use --start-standby.")
            if self.start_standby:
                start = time.monotonic()
                counter = Counter.start(self.spec, self.policy, self.snapshots)
                self.last = time.monotonic()
                mon.info["counter_ready_s"] = round(self.last - start, 3)
                self._mark_standby()
                print("Standby. CPU token count available. First generation loads weights.", flush=True)
            while not self.stopping.is_set():
                trigger = None
                margin = 0
                if counter is not None:
                    trigger = self.await_generation(counter)
                    if not trigger:
                        break
                    if self._model_stamp() != stamp:
                        raise RuntimeError(
                            "Local model files changed during standby. Restart the service."
                        )
                    if self.reserve_mib:
                        positions = trigger.wake.payload[1] + trigger.turn.cap
                        margin = self.reserve_mib + request_budget(self.spec, self.policy, positions)
                baseline = mon.system.get("swap_mib", 0) if counter is not None else 0
                resources = None
                if counter is not None and getattr(make_engine, "__init__", None) is Engine.__init__:
                    resources = counter.resources(self.spec, self.policy)
                startup = loaded_engine(
                    self.spec,
                    self.policy,
                    make_engine,
                    mon,
                    self.stopping,
                    swap_baseline=baseline,
                    resources=resources,
                    wake_margin=margin,
                    wake_cancel=trigger.cancel if trigger is not None else None,
                )
                with contextlib.ExitStack() as stack:
                    try:
                        engine = stack.enter_context(startup)
                    except WakeDeferred:
                        if trigger is None:
                            raise
                        engine = None
                    # Leave the exception handler first so traceback frames
                    # cannot own a partially constructed MLX model at reclaim.
                    del resources, startup
                    if engine is None:
                        self._defer_wake(trigger)
                        del trigger
                        continue
                    del trigger
                    if stamp is not None and self._model_stamp() != stamp:
                        raise RuntimeError(
                            "Local model files changed during loading. Restart the service."
                        )
                    if counter is not None:
                        engine.windows.cuts.update(counter.windows.cuts)
                        if isinstance(engine, Engine) and engine.backend.tok is counter.tok:
                            mon.info["host_reuses"] = mon.info.get("host_reuses", 0) + 1
                        counter = None
                        mon.info["reloads"] = mon.info.get("reloads", 0) + 1
                    if not self.dispatch(engine):
                        break
                    counter = Counter.detach(engine)
                    before = accelerator_bytes()
                # Both the context manager above and this local must release
                # their strong references before checking the actual allocator.
                del engine
                after = accelerator_bytes(reclaim=True)
                with mon.lock:
                    mon.info["unloads"] = mon.info.get("unloads", 0) + 1
                    if mon.info.get("last_park") in {"swap", "warning", "reserve"}:
                        mon.info["pressure_parks"] = mon.info.get("pressure_parks", 0) + 1
                    mon.info["standby_freed_mib"] = round(max(0, before - after) / 1048576, 2)
                    mon.info["standby_active_mib"] = round(after / 1048576, 2)
                self._mark_standby()
        finally:
            self.stopping.set()

    def _defer_wake(self, job):
        """Refuse only the exact wake request, even after a disconnect."""
        active = accelerator_bytes(reclaim=True)
        mon = self.monitor
        with mon.lock:
            job.wake = None
            queued = job in self.queue.jobs
            if queued:
                del self.queue.jobs[job]
                self._waiting()
                mon.info["wake_refusals"] = mon.info.get("wake_refusals", 0) + 1
            mon.info["deferred_loads"] = mon.info.get("deferred_loads", 0) + 1
            mon.info["standby_active_mib"] = round(active / MIB, 2)
        self.last = time.monotonic()
        self._mark_standby()
        if queued:
            with contextlib.suppress(ConnectionAbortedError):
                job.send("error", 429)

    def _mark_standby(self):
        mon = self.monitor
        self._short_since = None
        self.last_inference = None
        # The most recent periodic reading can still charge this worker for
        # the entire model. Refresh the VM before /ready can see standby.
        # A swap pause must still wait for the periodic recovery check.
        # Take the sampler lock before mon.lock, as in the background watcher.
        if mon.system.get("swap_recent_mib", 0) < PAUSE:
            mon.pulse()
        with mon.lock:
            mon.info["resident"] = dict(
                cache_mib=0,
                idle_mib=0,
                idle_branches=0,
                kv_mib=0,
                kv_capacity=0,
                recurrent_mib=0,
                checkpoints=0,
            )
            mon.state = "standby"
        mon.persist()

    def _model_stamp(self):
        # Guard against attaching the old tokenizer or SSD namespace to
        # replacement weights. This stat check is for trusted local files.
        stamp = []
        for root in filter(None, (self.spec.path, self.spec.draft)):
            for path in sorted(root.iterdir()):
                if (
                    path.suffix in (".safetensors", ".json", ".txt", ".jinja", ".model", ".tiktoken")
                    and path.is_file()
                ):
                    s = path.stat()
                    stamp.append(
                        (path.name, s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                    )
        return tuple(stamp)

    def plan_wake(self, counter, job):
        """Return an error for this job, or None if its CPU preparation fit."""
        mon = self.monitor
        if mon.backoff:
            return "error", 429
        try:
            job.wake = counter.admit(job.turn)
        except ContextFull:
            mon.info["wake_overflows"] = mon.info.get("wake_overflows", 0) + 1
            return "overflow", 400
        except Invalid:
            return "error", 400
        except MemoryError:
            self.stopping.set()
            return "error", 503
        return None

    def await_generation(self, counter):
        """Remain reachable with no live model. Never dequeue a wake request
        until the engine can accept it. Counts can be answered entirely on CPU.
        """
        mon = self.monitor
        while not self.stopping.is_set() and not mon.abort:
            self.pending.clear()
            self.service_probe(counter)
            if self.stopping.is_set() or mon.abort:
                break
            with mon.lock:
                front = next(iter(self.queue.jobs), None)
            # Tokenization can be slow. Keep disconnect, queue admission and
            # the memory watchdog responsive. Re-check identity before wake.
            error = None
            if front is not None and front.route != COUNT:
                error = self.plan_wake(counter, front)
            with mon.lock:
                if front is not next(iter(self.queue.jobs), None):
                    del front
                    continue
                if front is not None and front.route != COUNT and error is None:
                    memory = read_vm()
                    positions = front.wake.payload[1] + front.turn.cap
                    floor = self.reserve_mib + wake_budget(self.spec, self.policy, positions)
                    mon.info["last_wake_floor_mib"] = floor
                    if (
                        not mon.backoff
                        and not front.cancel.is_set()
                        and not self.stopping.is_set()
                        and not mon.abort
                        and memory
                        and memory.pressure == 1
                        and memory.reclaimable >= floor
                    ):
                        mon.state = "reloading"
                        return front
                    mon.info["wake_refusals"] = mon.info.get("wake_refusals", 0) + 1
                    error = "error", 429
                job = self.take(self.queue)
                del front
            if job is None:
                if self._idle_expired():
                    break
                self.pending.wait(0.2)
                continue
            try:
                if job.route == COUNT:
                    self.execute(counter, job)
                else:
                    job.send(*error)
            except ConnectionAbortedError:
                pass
            finally:
                self.last = time.monotonic()
                del job
        return False

    def maintain(self, engine):
        """Only the inference worker owns cache buffers, never the sampler."""
        mon = self.monitor
        current = mon.system
        pressure = current.get("pressure") != 1
        swapping = mon.backoff or current.get("swap_tick_mib", 0) >= 256
        expired = (
            self.cache_idle
            and self.last_inference is not None
            and time.monotonic() - self.last_inference >= self.cache_idle
        )
        # During a transient spike evict speculative branches first. Retire
        # active KV on sustained pressure, or after an explicit idle timeout.
        reset = self.last_inference is not None and (expired or (pressure and mon.bad >= 2))
        if reset:
            released = engine.release_prefixes()
            self.last_inference = None
            reason = "expiry" if expired else "pressure"
            mon.info["cache_resets"] = mon.info.get("cache_resets", 0) + 1
        elif (self.policy.hot_mib or self.spec.vision) and (pressure or swapping):
            released = engine.shed_idle()
            reason = "pressure"
        elif self.policy.hot_mib and self.cache_idle:
            released = engine.shed_idle(self.cache_idle)
            reason = "expiry"
        else:
            return
        if released or reset:
            if isinstance(engine, Engine):
                mon.info["resident"] = engine.residency()
            key = reason + "_evicted_mib"
            mon.info[key] = round(mon.info.get(key, 0) + released / 1048576, 2)
            mon.persist()

    def _reserve_due(self):
        """Yield idle weights if other apps took the explicit reserve.

        The machine can still show normal pressure. Require fresh, consecutive
        VM readings over a second to ignore transient peaks. A new wake will
        have to clear the full model floor as well as this reserve.
        """
        if not self.reserve_mib:
            return False
        vm = read_vm()
        if not vm or vm.pressure != 1 or vm.reclaimable >= self.reserve_mib:
            self._short_since = None
            return False
        now = time.monotonic()
        if self._short_since is None:
            self._short_since = now
        return now - self._short_since >= 1

    def _park_due(self, last_active):
        """Surrender an idle model early only when standby was requested.

        A one-sample warning can drop spare branches in maintain(). Don't
        unload weights for that alone. Critical conditions retain the hard
        stop path. Check both admission lanes under the submit lock.
        """
        if not self.standby_after:
            return False
        mon = self.monitor
        with mon.lock:
            if (
                mon.abort
                or self.stopping.is_set()
                or mon.current is not None
                or not self.queue.empty()
                or not self.probes.empty()
            ):
                return False
            if mon.system.get("swap_recent_mib", 0) >= PAUSE:
                reason = "swap"
            elif mon.system.get("pressure") == 2 and mon.bad >= 2:
                reason = "warning"
            elif self._reserve_due():
                reason = "reserve"
            elif time.monotonic() - last_active >= self.standby_after:
                reason = "idle"
            else:
                return False
            mon.state = "unloading"
            mon.info["last_park"] = reason
            return True

    def dispatch(self, engine):
        mon = self.monitor
        if isinstance(engine, Engine):
            engine.reserve_mib = self.reserve_mib
        if self.snapshots:
            engine.backend.disk = self.snapshots
        self.last = time.monotonic()
        last_active = self.last
        mon.state = "ready"
        mon.persist()
        print(
            f"Ready. Model startup {mon.info['startup']['ready_s']:.2f}s. Ctrl+C to unload.", flush=True
        )
        park = False
        try:
            while not self.stopping.is_set():
                if mon.abort:
                    print("Memory guard requested unload.", file=sys.stderr, flush=True)
                    break
                # Prefix expiry and idle model expiry have independent clocks.
                # maintain() can clear last_inference after releasing the KV.
                if self.last_inference is not None:
                    last_active = self.last_inference
                self.maintain(engine)
                # Clear before either queue check to avoid a lost wakeup.
                self.pending.clear()
                self.service_probe(engine)
                if self.stopping.is_set():
                    break
                job = self.take(self.queue)
                if job is None:
                    if self._idle_expired():
                        break
                    if self._park_due(last_active):
                        park = True
                        return True
                    self.pending.wait(0.2)
                    continue
                try:
                    self._short_since = None
                    if self.execute(engine, job) is PARK_AFTER_REQUEST:
                        park = True
                        return True
                except ConnectionAbortedError:
                    pass
                finally:
                    self.last = time.monotonic()
                    # Never pin the last request body (including images) in
                    # this worker frame while waiting for another request.
                    del job
        finally:
            if not park:
                self.stopping.set()


def accelerator_bytes(*, reclaim=False):
    import gc

    import mlx.core as mx

    mx.synchronize()
    if reclaim:
        gc.collect()
        mx.clear_cache()
    return mx.get_active_memory()


class HTTP(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, port, app):
        self.app = app
        self.slots = threading.BoundedSemaphore(24)
        super().__init__(("127.0.0.1", port), Handler)

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()

    def handle_error(self, *args):
        # Do not print a client's path, headers, request or exception content.
        problem = sys.exception()
        if not isinstance(problem, (ConnectionError, socket.timeout)):
            print("HTTP handler failed:", type(problem).__name__, file=sys.stderr, flush=True)


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "Atelier"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    timeout = 20

    def log_message(self, *args):
        pass

    @property
    def app(self):
        return self.server.app

    def headers_for(self, status, mime, size=None):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; connect-src 'self'; img-src 'self' data:; script-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

    def respond(self, status, body):
        data = compact(body).encode("utf-8")
        self.headers_for(status, "application/json", len(data))
        self.wfile.write(data)

    def failure(self, code):
        self.respond(code, error_body(self.route, code))

    def validate(self):
        self.route = self.path.partition("?")[0]
        hosts = {f"{name}:{self.server.server_port}" for name in ("localhost", "127.0.0.1")}
        if (
            self.headers.get("Host") not in hosts
            or self.headers.get("Origin") not in {None, *("http://" + h for h in hosts)}
            or self.headers.get("Sec-Fetch-Site") == "cross-site"
        ):
            self.failure(403)
            return False
        if self.route.startswith("/v1/"):
            bearer = (
                self.headers.get("Authorization", "").removeprefix("Bearer ")
                if self.headers.get("Authorization", "").startswith("Bearer ")
                else ""
            )
            key = self.headers.get("x-api-key", "")
            if not any(
                hmac.compare_digest(value.encode(), self.app.token.encode()) for value in (bearer, key)
            ):
                self.failure(401)
                return False
        return True

    def do_GET(self):
        if not self.validate():
            return
        if self.route in FILE_TYPES:
            filename, mime = FILE_TYPES[self.route]
            data = (ASSETS / filename).read_bytes()
            self.headers_for(200, mime, len(data))
            self.wfile.write(data)
        elif self.route == "/api/status":
            if self.headers.get("X-Atelier") != "board":
                return self.failure(403)
            self.respond(200, dict(self.app.monitor.snapshot(), state=self.app.availability))
        elif self.route in ("/health", "/ready"):
            state = self.app.availability
            status = 200 if self.route == "/health" or state in ("ready", "standby") else 503
            self.respond(status, dict(state=state, waiting=self.app.queue.qsize()))
        elif self.route == "/v1/models":
            self.respond(
                200,
                dict(
                    object="list",
                    data=[
                        dict(
                            id=self.app.spec.alias,
                            object="model",
                            created=int(self.app.monitor.info["since"]),
                            owned_by="local",
                            context_window=self.app.policy.context,
                            max_output_tokens=self.app.policy.output,
                        )
                    ],
                ),
            )
        else:
            self.failure(404)

    def do_POST(self):
        if not self.validate():
            return
        if self.route not in PATHS:
            return self.failure(404)
        if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
            return self.failure(411)
        try:
            length = int(self.headers["Content-Length"])
            if length < 1 or length > MAX_BODY:
                return self.failure(413)
            raw = self.rfile.read(length)
            if len(raw) != length:
                return self.failure(400)
            enc = self.headers.get("Content-Encoding", "identity")
            if enc == "gzip":
                with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
                    raw = f.read(MAX_BODY + 1)
                if len(raw) > MAX_BODY:
                    return self.failure(413)
            elif enc != "identity":
                return self.failure(400)
            body = strict_json(raw.decode("utf-8"))
            turn = parse(
                self.route,
                body,
                self.app.spec,
                self.app.policy,
                self.app.mode,
                self.headers.get("X-Atelier-Session", "local"),
            )
        except (ValueError, TypeError, RecursionError, EOFError, OSError, zlib.error):
            return self.failure(400)
        small = self.route == COUNT and len(raw) <= 512 * 1024
        del raw, body
        job = Job(turn, self.route, short_count=small)
        status = self.app.submit(job)
        if job.failed_tool_limit:
            return self.respond(status, error_body(self.route, status, failed_tools=True))
        if status != 200:
            return self.failure(status)
        wire = None if self.route == COUNT else Wire(self.route, self.app.spec.alias, turn.usage)
        streaming = turn.stream and self.route != COUNT
        started = False

        def events(pairs):
            nonlocal started
            if not started:
                self.headers_for(200, "text/event-stream")
                started = True
            for name, data in pairs:
                text = data if isinstance(data, str) else compact(data)
                line = (f"event: {name}\n" if name else "") + "data: " + text + "\n\n"
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()

        next_ping = time.monotonic() + 4
        try:
            while True:
                try:
                    # A cancelled tool turn can stay silent for an entire
                    # prefill or structured response. Detect disconnects
                    # promptly without sending more bytes to the client.
                    kind, data = job.events.get(timeout=0.06)
                except queue.Empty:
                    if self.app.stopping.is_set():
                        kind, data = "error", 503
                    else:
                        # Do not finish a long non-streaming generation after a
                        # client exits. A dropped socket is visible without writing.
                        if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(
                            1, socket.MSG_PEEK
                        ):
                            break
                        if streaming and time.monotonic() >= next_ping:
                            events([])
                            self.wfile.write(b": keep-alive\n\n")
                            next_ping = time.monotonic() + 4
                        continue
                if kind in ("error", "overflow"):
                    body = error_body(self.route, data)
                    if kind == "overflow":
                        body["error"].update(
                            message="Prompt is too long for the local input + output window. Compact the history or request fewer output tokens."
                        )
                        if self.route not in (MESSAGE, COUNT):
                            body["error"]["code"] = "context_length_exceeded"
                    if started:
                        events([("error", {"type": "error", **body})])
                    else:
                        self.respond(data, body)
                    return
                if kind == "count":
                    return self.respond(200, data)
                if kind == "start":
                    events(wire.start(data))
                elif kind == "text":
                    events(wire.text(data))
                elif kind == "result":
                    if streaming:
                        events(wire.end(data))
                    else:
                        self.respond(200, wire.response(data))
                    return
        except (TimeoutError, ConnectionError):
            pass
        finally:
            self.app.disconnect(job)


def session_path(port):
    return home() / "live" / f"{port}.json"


def serve(app, port, make_engine=Engine, announce=None):
    server = HTTP(port, app)
    port = server.server_port
    state = session_path(port)
    mon = app.monitor
    address = f"http://127.0.0.1:{port}"
    listener = None
    try:
        private_dir(home())
        save(state, dict(url=address, model=app.spec.alias, pid=os.getpid(), token=app.token))
        print("Atelier MLX ·", app.spec.alias, "·", address, flush=True)
        threading.Thread(target=mon.watch, args=(app.stopping,), daemon=True).start()
        listener = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
        listener.start()
        if announce:
            announce(port)
        app.work(make_engine)
    finally:
        app.stopping.set()
        with mon.lock:
            app.queue.jobs.clear()
            app.probes.jobs.clear()
            app._waiting()
        if mon.current:
            mon.finalize(499)
        mon.state = "stopped"
        if mon.total or mon.file and mon.file.exists():
            mon.persist()
        if state.exists() and json.loads(state.read_bytes())["token"] == app.token:
            state.unlink()
        if listener and listener.is_alive():
            server.shutdown()
        server.server_close()
