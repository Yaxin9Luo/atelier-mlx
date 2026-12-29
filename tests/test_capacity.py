import io
import json
from contextlib import redirect_stdout
from dataclasses import replace
from unittest.mock import patch

from atelier_mlx import cli
from atelier_mlx.capacity import estimate, request_budget, wake_budget
from atelier_mlx.config import MIB, Model, link, policy, recurrent_bytes, resolve
from atelier_mlx.memory import start_budget
from atelier_mlx.server import Gateway

from .support import HYBRID, MAC, PLAN, TEXT, HomeTest


class Capacity(HomeTest):
    def test_only_full_attention_pages_can_reduce_the_increment(self):
        spec = replace(HYBRID, snapshot_bytes=146 * MIB + 1)
        for bits, page in ((16, 16), (8, 8.5), (4, 4.5)):
            plan = replace(PLAN, kv_bits=bits)
            size = request_budget(spec, plan, 769)
            self.assertEqual(size, int(5 * page + 146) + 1)
            self.assertEqual(size, request_budget(spec, plan, 769, credit=255))
            self.assertEqual(size - 2 * page, request_budget(spec, plan, 769, credit=767))
            with self.assertRaises(ValueError):
                request_budget(spec, plan, 769, credit=770)

    def test_reserve_cannot_exceed_machine(self):
        for value in (-1, True, 36000):
            with self.assertRaises(ValueError):
                Gateway(HYBRID, PLAN, MAC, reserve_mib=value)

    def test_wake_budget_reserves_rounded_input_and_reply_plus_one_page(self):
        hybrid = replace(HYBRID, snapshot_bytes=146 * MIB + 1)
        plan = policy(hybrid, MAC)
        floor = start_budget(hybrid)
        self.assertEqual(wake_budget(hybrid, plan, 256), floor + 32 + 147)
        self.assertEqual(wake_budget(hybrid, plan, 257), floor + 48 + 147)
        packed = replace(plan, kv_bits=4)
        self.assertLess(wake_budget(hybrid, packed, 8192), wake_budget(hybrid, plan, 8192))
        self.assertEqual(wake_budget(TEXT, policy(TEXT, MAC), 1), start_budget(TEXT) + 72)

    def test_group_cost_and_namespace(self):
        default = policy(HYBRID, MAC, kv_bits=4)
        small = policy(HYBRID, MAC, kv_bits=4, kv_group=32)
        self.assertNotIn("kv_group", default.public())
        self.assertEqual(small.public()["kv_group"], 32)
        report = estimate(HYBRID, small)
        self.assertEqual([r["window_bytes"] // MIB for r in report["layouts"]], [2048, 1152, 640])
        self.assertEqual(report["group"], 32)
        with self.assertRaises(ValueError):
            policy(TEXT, MAC, kv_bits=16, kv_group=32)
        for bad in (0, 16, 32.0, True, None):
            with self.assertRaises(ValueError):
                policy(TEXT, MAC, kv_bits=4, kv_group=bad)

    def test_metadata_matches_physical_hybrid_sample(self):
        path = self.model(hybrid=True)
        cfg = json.loads((path / "config.json").read_text())
        cfg["text_config"].update(
            num_hidden_layers=64,
            num_key_value_heads=4,
            head_dim=256,
            dtype="bfloat16",
            linear_conv_kernel_dim=4,
            linear_num_key_heads=16,
            linear_num_value_heads=48,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
        )
        (path / "config.json").write_text(json.dumps(cfg))
        spec = Model.inspect("hybrid", path)
        self.assertEqual(spec.snapshot_bytes, 146.8125 * MIB)
        self.assertEqual(spec.kv_bytes, 65536)
        self.assertIsNone(recurrent_bytes({}, 48))
        self.assertEqual(recurrent_bytes({}, 0), 0)
        plan = policy(spec, MAC, 32768, 4096, hot_mib=320)
        budget = estimate(spec, plan)
        self.assertEqual(budget["compact_hint"], 22937)
        self.assertEqual(budget["snapshot_bytes"], spec.snapshot_bytes)
        self.assertEqual([r["window_bytes"] // MIB for r in budget["layouts"]], [2048, 1088, 576])
        self.assertEqual([r["one_parked_prefix"] for r in budget["layouts"]], [2560, 5120, 9728])
        self.assertEqual(budget, Gateway(spec, plan, MAC, record=False).monitor.info["budget"])
        self.assertIsNone(estimate(HYBRID, plan)["layouts"][0]["one_parked_prefix"])

    def test_capacity_round_trip_never_increases_admission(self):
        for spec in (TEXT, HYBRID):
            for n in (512, 4095, 4096, 4097, 32768, 49152):
                report = estimate(spec, policy(spec, MAC, n))
                for row in report["layouts"]:
                    bits, mib = row["bits"], row["target_mib"]
                    plan = policy(spec, MAC, n, kv_mib=mib, kv_bits=bits)
                    self.assertEqual(plan.context, n)
                    with self.assertRaises(ValueError):
                        policy(spec, MAC, n, kv_mib=mib - 1, kv_bits=bits)
                    with self.assertRaises(ValueError):
                        policy(spec, MAC, 120000, kv_mib=32768, kv_bits=bits)
        self.assertEqual(policy(HYBRID, MAC, kv_mib=1024).context, 16128)
        self.assertEqual(policy(TEXT, MAC, kv_mib=612).context, 4096)
        for n in (False, 0, -10, 1, 100.0, 32769):
            with self.assertRaises(ValueError):
                policy(TEXT, MAC, kv_mib=n)

    def test_plan_and_serve_derive_the_same_window_without_a_worker(self):
        link(Model.inspect("linked", self.model()))
        model = resolve("linked")
        args = ["linked", "--kv-mib", "4", "--kv-bits", "8", "--hot-mib", "160"]
        with (
            patch.object(cli.Hardware, "detect", return_value=MAC),
            patch.object(cli, "require_runtime") as check,
            patch.object(cli, "serve") as start,
            patch.object(cli, "device_lock") as lock,
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(cli.main(["plan", *args, "--json"]), 0)
            check.assert_not_called()
            lock.assert_not_called()
            start.assert_not_called()
            report = json.loads(out.getvalue())
            self.assertNotIn(str(model.path), out.getvalue())
            self.assertEqual(
                cli.main(["serve", *args, "--reserve-mib", "768", "--no-record", "--no-profile"]), 0
            )
            gateway = start.call_args.args[0]
            self.assertEqual(gateway.reserve_mib, 768)
            self.assertEqual(
                gateway.monitor.info["wake_floor_mib"], 768 + wake_budget(model, gateway.policy, 2)
            )
            self.assertEqual(report["budget"], gateway.monitor.info["budget"])
            self.assertEqual(report["policy"], gateway.policy.public())
            self.assertEqual(report["budget"]["snapshot_bytes"], 0)
