from __future__ import annotations

import gc
import io
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from atelier_mlx.context import ToolWindows
from atelier_mlx.engine import Counter, Engine
from atelier_mlx.memory import PAUSE, UNLOAD, InsufficientRoom, MemoryStop, Reading, ReserveLost
from atelier_mlx.protocol import CHAT, COUNT, Invalid
from atelier_mlx.resident import Prompt
from atelier_mlx.server import Gateway, Job
from atelier_mlx.startup import loaded_engine
from atelier_mlx.telemetry import Monitor

from .support import HYBRID, MAC, PLAN, TEXT, HomeTest, request
from .test_context import case, tokens
from .test_server import Synthetic, eventually


class Offline(Synthetic):
    def __init__(self, spec, plan):
        super().__init__()
        self.spec = spec
        self.policy = plan
        self.backend = SimpleNamespace(tok=Mock(), disk=None)
        self.backend.tok.apply_chat_template.return_value = [1, 2, 3]
        if spec.vision:
            self.backend.model = SimpleNamespace(
                config=SimpleNamespace(video_token_id=81, image_token_id=80)
            )
            self.backend.vision = SimpleNamespace(pre=Mock())
        self.windows = ToolWindows()

    def close(self):
        self.windows.clear()
        super().close()


class StandbyTests(HomeTest):
    def test_losing_an_active_reserve_unloads_and_resumes_the_next_queued_request(self):
        app, make, workers, _ = self.fixture()
        self.enterContext(patch("atelier_mlx.telemetry.read_vm", return_value=Reading(1, 0, 8192)))
        app.standby_after = 300
        app.reserve_mib = 768
        next_job = Job(request(), CHAT)

        def interrupt(turn, update, emit):
            update(phase="prefill", input=1024, prefill_done=0, prefill_checks=1)
            self.assertEqual(app.submit(next_job), 200)
            raise ReserveLost()

        def factory(*args):
            machine = make(*args)
            if len(workers) == 1:
                machine.run = interrupt
            return machine

        with ThreadPoolExecutor(max_workers=1) as pool:
            work = pool.submit(app.work, factory)
            try:
                eventually(lambda: app.monitor.state == "ready")
                first = Job(request(), CHAT)
                self.assertEqual(app.submit(first), 200)
                self.assertEqual(first.events.get(timeout=2), ("error", 429))
                eventually(lambda: len(app.monitor.rows) == 2)
                self.assertEqual([r["status"] for r in app.monitor.rows], [429, 200])
                self.assertEqual(app.monitor.rows[0]["reserve_lost"], 1)
                self.assertEqual(app.monitor.rows[0]["prefill_checks"], 1)
                self.assertEqual(app.monitor.info["reserve_interruptions"], 1)
                self.assertEqual(app.monitor.info["pressure_parks"], 1)
                self.assertEqual(app.monitor.info["reloads"], 1)
                self.assertEqual(len(workers), 2)
                self.assertIsNone(workers[0]())
                self.assertFalse(app.stopping.is_set())
            finally:
                app.stopping.set()
                app.pending.set()
                work.result(timeout=4)

    def test_nonrecoverable_active_reserve_loss_stops_without_capability_to_park(self):
        app, make, _, _ = self.fixture()
        app.standby_after = 0
        machine = make(app.spec, PLAN)
        machine.run = Mock(side_effect=ReserveLost())
        app.monitor.system = {"pressure": 1}
        request_job = Job(request(), CHAT)
        app.execute(machine, request_job)
        self.assertEqual(request_job.events.get_nowait(), ("error", 503))
        self.assertTrue(app.stopping.is_set())

    def test_active_reserve_applies_only_on_a_sample_and_first_reclaims_spares(self):
        engine = Engine.__new__(Engine)
        engine.trim_working_set = Mock(return_value=12345)
        self.assertIsNone(engine._running_guard(Reading(1, 0, 999)))
        engine.reserve_mib = 1000
        self.assertIsNone(engine._running_guard(None))
        self.assertIsNone(engine._running_guard(Reading(1, 0, 1000)))
        engine.trim_working_set.assert_not_called()
        with patch("atelier_mlx.engine.read_vm", return_value=Reading(1, 0, 1100)) as refresh:
            self.assertEqual(engine._running_guard(Reading(1, 0, 999)), 12345)
            for after in (Reading(1, 0, 999), Reading(2, 0, 1100), None):
                refresh.return_value = after
                with self.assertRaises(ReserveLost):
                    engine._running_guard(Reading(1, 0, 999))
        self.assertEqual(engine.trim_working_set.call_count, 4)

    def test_reserved_wake_preserves_counter_and_accepts_the_next_request(self):
        app, make, machines, vm = self.fixture()
        app.start_standby = True
        app.reserve_mib = 1024
        cold = Counter.detach(Offline(TEXT, PLAN))
        sensor = Reading(1, 0, 8192)

        def first(*args):
            worker = make(*args)
            if len(machines) == 1:
                # Admission passed. Another process then took the spare room.
                reading.return_value = Reading(1, 0, 512)
            return worker

        with (
            patch("atelier_mlx.telemetry.read_vm", return_value=sensor) as reading,
            patch.object(Counter, "start", return_value=cold) as start,
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            future = executor.submit(app.work, first)
            try:
                eventually(lambda: app.monitor.state == "standby")
                trigger = Job(request(), CHAT)
                self.assertEqual(app.submit(trigger), 200)
                self.assertEqual(trigger.events.get(timeout=2), ("error", 429))
                self.assertIsNone(trigger.wake)
                self.assertEqual(app.monitor.info["deferred_loads"], 1)
                self.assertEqual(app.monitor.info["wake_refusals"], 1)
                self.assertFalse(app.monitor.info.get("reloads"))
                self.assertEqual(app.monitor.total, 0)
                self.assertEqual(app.monitor.state, "standby")
                self.assertFalse(app.stopping.is_set())
                reading.return_value = sensor
                app.monitor.pulse()
                count = Job(request(), COUNT)
                self.assertEqual(app.submit(count), 200)
                self.assertEqual(count.events.get(timeout=2)[0], "count")
                self.assertEqual(app.submit(Job(request(), CHAT)), 200)
                eventually(lambda: app.monitor.info.get("unloads") == 1)
                self.assertEqual(app.monitor.total, 1)
                self.assertEqual(app.monitor.info["reloads"], 1)
                self.assertEqual(len(machines), 2)
                start.assert_called_once()
            finally:
                app.stopping.set()
                app.pending.set()
            future.result(timeout=2)

    def test_cancelled_load_does_not_remove_an_equal_queued_request(self):
        app, _, _, _ = self.fixture()
        app.monitor.state = "reloading"
        app.monitor.system.update(pressure=1, swap_mib=0)
        first, other = Job(request(), CHAT), Job(request(), CHAT)
        self.assertEqual(app.submit(first), 200)
        self.assertEqual(app.submit(other), 200)
        app.disconnect(first)
        app._defer_wake(first)
        self.assertEqual(app.monitor.waiting, 1)
        self.assertIs(app.take(app.queue), other)
        self.assertTrue(first.events.empty() and other.events.empty())
        self.assertFalse(app.monitor.info.get("wake_refusals"))

    def test_standby_readiness_samples_memory_after_unloading(self):
        app = Gateway(HYBRID, PLAN, MAC, standby_after=1, record=False)
        mon = app.monitor
        floor = mon.info["wake_floor_mib"]
        mon.state = "unloading"
        mon.system.update(pressure=1, reclaimable_mib=floor - 1)
        with patch("atelier_mlx.telemetry.read_vm", return_value=Reading(1, 0, floor + 1)):
            app._mark_standby()
        self.assertEqual(app.availability, "standby")
        # Conversely, a stale high reading must not announce readiness if
        # pressure elsewhere has consumed the memory that was just freed.
        mon.state = "unloading"
        with patch("atelier_mlx.telemetry.read_vm", return_value=Reading(1, 0, floor - 1)):
            app._mark_standby()
        self.assertEqual(app.availability, "headroom")
        with patch("atelier_mlx.telemetry.read_vm", return_value=Reading(2, 0, floor + 1)):
            app._mark_standby()
        self.assertEqual(app.availability, "pressure")

    def test_reuse_only_matching_cpu_resources_within_one_worker(self):
        for spec in (TEXT, HYBRID):
            engine = Offline(spec, PLAN)
            counter = Counter.detach(engine)
            tokenizer, processor = counter.resources(spec, PLAN)
            self.assertIs(tokenizer, engine.backend.tok)
            self.assertIs(processor, engine.backend.vision.pre if spec.vision else None)
            with self.assertRaises(ValueError):
                counter.resources(replace(spec), PLAN)
            with self.assertRaises(ValueError):
                counter.resources(spec, replace(PLAN))
            counter.geometry = None if spec.vision else (1, 2, None)
            with self.assertRaises(ValueError):
                counter.resources(spec, PLAN)

    def test_detached_counter_does_not_own_model_or_last_prompt(self):
        engine = Offline(HYBRID, PLAN)
        engine.backend.model = Mock(config=engine.backend.model.config)
        ref = weakref.ref(engine.backend.model)
        engine.backend.history = [100, 200]
        engine_ref = weakref.ref(engine)
        counter = Counter.detach(engine)
        del engine
        gc.collect()
        self.assertIsNone(engine_ref())
        self.assertIsNone(ref())
        self.assertFalse(hasattr(counter, "history"))
        self.assertEqual(counter.prepare(request(), count=True), 3)
        with self.assertRaises(Invalid):
            counter.prepare(request())
        for placeholder in (80, 81):
            counter.tok.apply_chat_template.return_value = [1, placeholder]
            with self.assertRaises(Invalid):
                counter.prepare(request(), count=True)

    def fixture(self):
        spec = replace(TEXT, path=self.folder)
        app = Gateway(spec, PLAN, MAC, standby_after=0.06, record=False)
        machines = []

        def make(*args):
            worker = Offline(*args)
            machines.append(weakref.ref(worker))
            return worker

        for cm in (
            patch("atelier_mlx.telemetry.read_vm", return_value=None),
            patch("atelier_mlx.telemetry.sample", return_value=dict(pressure=1, swap_mib=0)),
            patch(
                "atelier_mlx.server.accelerator_bytes",
                side_effect=lambda reclaim=False: 0 if reclaim else 2**30,
            ),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            self.enterContext(cm)
        vm = self.enterContext(patch("atelier_mlx.server.read_vm", return_value=Reading(1, 0, 8192)))
        return app, make, machines, vm

    def test_start_parked_refuses_to_allocate_until_generation(self):
        app, make, machines, vm = self.fixture()
        app.start_standby = True
        cold = Counter.detach(Offline(TEXT, PLAN))
        with (
            patch.object(Counter, "start", return_value=cold),
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            future = executor.submit(app.work, make)
            try:
                eventually(lambda: app.monitor.state == "standby")
                app.monitor.system.update(reclaimable_mib=400)
                vm.return_value = Reading(1, 0, 400)
                self.assertEqual(app.availability, "headroom")
                for short in (False, True):
                    job = Job(replace(request(), preflight=True), COUNT, short_count=short)
                    self.assertEqual(app.submit(job), 200)
                    kind, result = job.events.get(timeout=2)
                    self.assertEqual(kind, "count")
                    self.assertFalse(result["atelier"]["wake"]["estimated_room"])
                self.assertFalse(machines)
                # A longer prompt does not fit just because a small one would.
                app.monitor.system.update(reclaimable_mib=3150)
                vm.return_value = Reading(1, 0, 3150)
                cold.tok.apply_chat_template.return_value = [7] * 1152
                self.assertEqual(app.availability, "standby")
                refused = Job(request(), CHAT)
                self.assertEqual(app.submit(refused), 200)
                self.assertEqual(refused.events.get(timeout=2), ("error", 429))
                self.assertFalse(machines)
                app.monitor.system.update(reclaimable_mib=8192)
                vm.return_value = Reading(1, 0, 8192)
                self.assertEqual(app.availability, "standby")
                self.assertEqual(app.submit(Job(request(), CHAT)), 200)
                eventually(lambda: app.monitor.info.get("unloads") == 1)
                self.assertEqual(len(machines), 1)
                self.assertEqual(app.monitor.info["reloads"], 1)
                self.assertEqual(app.monitor.total, 1)
            finally:
                app.stopping.set()
                app.pending.set()
            future.result(timeout=2)

    def test_cache_expiry_keeps_its_own_clock(self):
        app, make, *_ = self.fixture()
        app.cache_idle = 5
        app.standby_after = 60
        app.monitor.info["startup"] = dict(ready_s=0.1)
        engine = make(TEXT, PLAN)
        engine.release_prefixes = Mock(return_value=2**20)
        clock = [0]
        ticks = iter([55, 61, 62, 116])

        def advance(_):
            clock[0] = next(ticks)
            if clock[0] == 55:
                app.submit(Job(request(), CHAT))

        with (
            patch("atelier_mlx.server.time", SimpleNamespace(monotonic=lambda: clock[0])),
            patch.object(app.pending, "wait", side_effect=advance),
        ):
            self.assertTrue(app.dispatch(engine))
        self.assertEqual(clock[0], 116)
        engine.release_prefixes.assert_called_once()
        self.assertEqual(app.monitor.info["last_park"], "idle")

    def test_early_park_requires_opt_in_persistent_warning_and_both_queues_idle(self):
        app, *_ = self.fixture()
        mon = app.monitor
        mon.state = "ready"
        mon.system.update(pressure=1)
        regular = Job(request(), CHAT)
        probe = Job(request(), COUNT, short_count=True)
        for job in (regular, probe):
            self.assertEqual(app.submit(job), 200)
        app.standby_after = 3600
        mon.system.update(pressure=2)
        mon.bad = 2
        self.assertFalse(app._park_due(app.started))
        app.disconnect(regular)
        self.assertFalse(app._park_due(app.started))
        app.disconnect(probe)
        mon.current = {"id": 3}
        self.assertFalse(app._park_due(app.started))
        mon.current = None
        mon.bad = 1
        self.assertFalse(app._park_due(app.started))
        mon.bad = 2
        app.standby_after = 0
        self.assertFalse(app._park_due(app.started))
        app.standby_after = 3600
        self.assertTrue(app._park_due(app.started))
        self.assertEqual(mon.info["last_park"], "warning")
        self.assertEqual(mon.state, "unloading")

    def test_idle_reserve_requires_a_sustained_shortage_and_opt_in(self):
        app, _, _, vm = self.fixture()
        app.standby_after = 60
        app.monitor.state = "ready"
        app.monitor.system.update(pressure=1)
        vm.return_value = Reading(1, 0, 511)
        with patch("atelier_mlx.server.time.monotonic", return_value=10) as clock:
            self.assertFalse(app._park_due(10))
            vm.assert_not_called()
            app.reserve_mib = 512
            self.assertFalse(app._park_due(10))
            clock.return_value = 10.95
            self.assertFalse(app._park_due(10))
            vm.return_value = Reading(1, 0, 512)
            self.assertFalse(app._park_due(10))
            vm.return_value = Reading(1, 0, 511)
            clock.return_value = 12
            self.assertFalse(app._park_due(10))
            clock.return_value = 13
            app.standby_after = 0
            self.assertFalse(app._park_due(10))
            app.standby_after = 60
            self.assertTrue(app._park_due(10))
            self.assertEqual(app.monitor.info["last_park"], "reserve")
            self.assertEqual(app.monitor.state, "unloading")

    def test_swap_burst_parks_idle_worker_and_requires_safe_recovery(self):
        app, make, machines, _ = self.fixture()
        app.standby_after = 3600
        mon = app.monitor
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(app.work, make)
            try:
                eventually(lambda: mon.state == "ready")
                with mon.lock:
                    mon.system.update(pressure=1, swap_recent_mib=PAUSE - 1)
                    self.assertFalse(app._park_due(app.started))
                    mon.system.update(swap_recent_mib=PAUSE)
                app.pending.set()
                eventually(lambda: mon.state == "standby")
                self.assertIsNone(machines[0]())
                self.assertEqual(mon.info["last_park"], "swap")
                self.assertEqual(mon.info["pressure_parks"], 1)
                self.assertEqual(app.submit(Job(request(), CHAT)), 429)
                self.assertEqual(len(machines), 1)
                mon.system.update(swap_recent_mib=0)
                self.assertEqual(app.submit(Job(request(), CHAT)), 200)
                eventually(lambda: mon.total == 1)
                self.assertEqual(len(machines), 2)
                self.assertEqual(mon.rows[-1]["status"], 200)
                self.assertEqual(mon.info["reloads"], 1)
                with mon.lock:
                    mon.system.update(swap_recent_mib=UNLOAD)
                    mon._check_burst(mon.system)
                    self.assertTrue(mon.abort)
                    self.assertFalse(app._park_due(app.started))
                app.pending.set()
                future.result(timeout=2)
                self.assertEqual(mon.info["unloads"], 1)
            finally:
                app.stopping.set()
                app.pending.set()

    def test_idle_retains_already_queued_clients_and_closes_admission(self):
        for short in (False, True):
            app, *_ = self.fixture()
            app.idle = 1
            app.monitor.state = "standby"
            app.last -= 3
            job = Job(request(), COUNT, short_count=short)
            self.assertEqual(app.submit(job), 200)
            self.assertFalse(app._idle_expired())
            app.disconnect(job)
            self.assertTrue(app._idle_expired())
            self.assertEqual(app.submit(Job(request(), CHAT)), 503)

    def test_bad_or_cancelled_first_turn_does_not_wake_the_next_client(self):
        app, _, _, _ = self.fixture()
        app.monitor.state = "standby"
        idle = Counter.detach(Offline(TEXT, PLAN))
        first = Job(request(), CHAT)
        second = Job(request(), COUNT)
        app.submit(first)
        app.submit(second)
        original = idle.admit

        def disconnect(turn):
            app.disconnect(first)
            return original(turn)

        with (
            patch.object(idle, "admit", side_effect=disconnect),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            worker = pool.submit(app.await_generation, idle)
            try:
                self.assertEqual(second.events.get(timeout=2)[0], "count")
                self.assertFalse(worker.done())
                self.assertEqual(app.monitor.state, "standby")
                self.assertTrue(first.events.empty())
            finally:
                app.stopping.set()
                app.pending.set()
            self.assertFalse(worker.result(timeout=2))

    def test_wake_reuses_only_the_checked_job_and_does_not_rerender(self):
        engine = Engine.__new__(Engine)
        engine.spec, engine.backend = TEXT, Offline(TEXT, PLAN).backend
        engine.policy = replace(PLAN, hot_mib=0)
        engine.windows, engine.scope = ToolWindows(), None
        engine.backend.reset = Mock()
        engine.backend.expand = lambda ids, images: (ids, [])
        turn = request()
        idle = Counter.detach(engine)
        wake = idle.admit(turn)
        engine.backend.tok.apply_chat_template.reset_mock()
        self.assertEqual(engine.prepare(turn, wake=wake), ([1, 2, 3], []))
        engine.backend.tok.apply_chat_template.assert_not_called()
        with self.assertRaises(Invalid):
            engine.prepare(request(), wake=wake)

    def test_initial_load_honors_additional_reserve(self):
        app, make, machines, _ = self.fixture()
        app = Gateway(app.spec, PLAN, MAC, reserve_mib=6000, record=False)
        with self.assertRaises(MemoryStop):
            app.work(make)
        self.assertFalse(machines)

    def test_admission_credits_only_recoverable_positions_before_a_fork(self):
        engine = Engine.__new__(Engine)
        engine.spec, engine.backend = TEXT, Offline(TEXT, PLAN).backend
        engine.reserve_mib, engine.policy = 768, PLAN
        turn = request(max_tokens=128)
        engine.scope = turn.scope
        ids = list(range(1140))
        active = Prompt(ids[:1024], [], 0)
        engine.backend.prompt = Mock(return_value=active)
        engine.backend.tok.apply_chat_template.return_value = ids
        engine.backend.expand = Mock(return_value=(ids, []))
        engine.backend.reset = Mock()
        engine.windows = ToolWindows()
        with patch("atelier_mlx.engine.read_vm", return_value=Reading(1, 0, 840)) as vm:
            # 1,268 positions round to 5 pages + 1 spare. 4 are held.
            stats = {}
            self.assertEqual(engine.prepare(turn, stats=stats), (ids, []))
            self.assertEqual((stats["request_floor_mib"], stats["credited_mib"]), (840, 144))
            engine.backend.expand.reset_mock()
            for blocked in (replace(turn, scope="unrelated"), replace(turn, cap=512)):
                if blocked.cap > PLAN.output:
                    engine.policy = replace(PLAN, output=512)
                with self.assertRaises(InsufficientRoom):
                    engine.prepare(blocked)
            engine.policy = PLAN
            for reading in (Reading(1, 0, 839), Reading(2, 0, 9000), None):
                vm.return_value = reading
                with self.assertRaises(InsufficientRoom):
                    engine.prepare(turn)
            engine.backend.reset.assert_not_called()
            engine.backend.expand.assert_not_called()
            self.assertEqual(engine.scope, turn.scope)
            self.assertFalse(engine.windows.cuts)
            engine.backend.prompt.return_value = Prompt(ids, [], 0, (480, 768, 1152))
            self.assertEqual(engine._credit(turn, ids), 768)
            self.assertEqual(engine._credit(turn, ids[:700]), 480)
            self.assertEqual(engine._credit(turn, ids[:475]), 0)
            self.assertEqual(engine._credit(replace(turn, images=[{}]), ids), 0)
            engine.backend.disk = object()
            self.assertEqual(engine._credit(turn, ids), 0)

    def test_resident_rejection_does_not_reset_or_begin_a_stream(self):
        app, make, *_ = self.fixture()
        worker = make(TEXT, PLAN)
        app.reserve_mib = 8150
        turn = request(stream=True)
        counter = Job(replace(turn, preflight=True), COUNT)
        app.execute(worker, counter)
        report = counter.events.get_nowait()[1]["atelier"]["resident"]
        self.assertFalse(report["estimated_room"])
        self.assertEqual(report["fresh_mib"], 8222)
        job = Job(turn, CHAT)
        with patch.object(worker, "run", side_effect=InsufficientRoom(8222)):
            app.execute(worker, job)
        self.assertEqual(job.events.get_nowait(), ("error", 429))
        self.assertTrue(job.events.empty())
        self.assertEqual(app.monitor.rows[-1]["memory_refused"], 1)
        self.assertEqual(worker.resets, 0)
        self.assertFalse(app.stopping.is_set())

    def test_counts_use_cpu_and_cannot_delay_unload(self):
        app, make, machines, mem = self.fixture()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(app.work, make)
            try:
                eventually(lambda: app.monitor.state == "standby")
                self.assertIsNone(machines[0]())
                self.assertEqual(app.monitor.info["standby_freed_mib"], 1024)
                for short in (True, False):
                    job = Job(replace(request(), preflight=True), COUNT, short_count=short)
                    self.assertEqual(app.submit(job), 200)
                    kind, reply = job.events.get(timeout=2)
                    self.assertEqual((kind, reply["input_tokens"]), ("count", 3))
                    self.assertEqual(reply["atelier"]["context"], PLAN.context)
                self.assertEqual(app.monitor.info["standby_counts"], 2)
                self.assertEqual(len(machines), 1)
                self.assertFalse(app.monitor.total)
                mem.return_value = Reading(1, 0, 400)
                wait = Job(request(), CHAT)
                self.assertEqual(app.submit(wait), 200)
                self.assertEqual(wait.events.get(timeout=2), ("error", 429))
                self.assertEqual(app.monitor.info["wake_refusals"], 1)
                self.assertEqual(len(machines), 1)
                mem.return_value = Reading(1, 0, 8192)
                for i in (1, 2):
                    go = Job(request(), CHAT)
                    self.assertEqual(app.submit(go), 200)
                    eventually(
                        lambda i=i: app.monitor.total == i and app.monitor.info.get("unloads") == i + 1
                    )
                    self.assertEqual(len(machines), i + 1)
                    self.assertTrue(all(w() is None for w in machines))
                    self.assertEqual(app.monitor.info["reloads"], i)
                    self.assertEqual(app.monitor.rows[-1]["status"], 200)
            finally:
                app.stopping.set()
                app.pending.set()
            future.result(timeout=2)

    def test_changed_model_during_standby_prevents_resuming(self):
        app, make, machines, _ = self.fixture()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(app.work, make)
            try:
                eventually(lambda: app.monitor.state == "standby")
                (self.folder / "tokenizer.json").write_text("{}")
                self.assertEqual(app.submit(Job(request(), CHAT)), 200)
                with self.assertRaisesRegex(RuntimeError, "changed during standby"):
                    future.result(timeout=2)
                self.assertEqual(len(machines), 1)
                self.assertTrue(app.stopping.is_set())
            finally:
                app.stopping.set()
                app.pending.set()

    def test_idle_exit_still_applies_and_reload_swap_budget_is_per_load(self):
        app, make, machines, _ = self.fixture()
        app.idle = 0.3
        # Force distinct park / exit boundaries even if the OS doesn't
        # schedule the test worker during the entire 0.06–0.3 s window.
        with patch("atelier_mlx.server.time") as clock:
            clock.monotonic.return_value = app.started

            def advance(delay):
                clock.monotonic.return_value += delay
                self.assertLess(clock.monotonic.return_value, app.started + 2)

            with patch.object(app.pending, "wait", side_effect=advance):
                app.work(make)
        self.assertEqual(len(machines), 1)
        self.assertTrue(app.stopping.is_set())
        self.assertEqual(app.monitor.info["unloads"], 1)
        monitor = Monitor({}, record=False)
        monitor.swap = 0
        with patch("atelier_mlx.telemetry.sample", return_value=dict(pressure=1, swap_mib=950)):
            with loaded_engine(TEXT, PLAN, Offline, monitor, swap_baseline=900):
                self.assertFalse(monitor.abort)
            with self.assertRaisesRegex(RuntimeError, "swap"):
                with loaded_engine(TEXT, PLAN, Offline, monitor, swap_baseline=400):
                    self.fail("Unsafe reload")

    def test_retains_cuts_across_unload_and_drops_cache_buffers(self):
        engine = Offline(TEXT, replace(PLAN, compact_tools=True))
        original = case()
        _, _, cut = engine.windows.plan(original, PLAN, tokens)
        engine.windows.commit(original.scope, cut)
        counter = Counter.detach(engine)
        engine.close()
        self.assertEqual(len(counter.windows.cuts), 1)
        self.assertNotIn("COBALT", repr(counter.windows.cuts))
        self.assertIsNone(counter.disk)
