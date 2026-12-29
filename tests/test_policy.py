import io
import json
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from unittest.mock import patch

from atelier_mlx import cli
from atelier_mlx.catalog import verify_preset
from atelier_mlx.config import (
    GIB,
    VERSIONS,
    Model,
    link,
    policy,
    registry,
    require_runtime,
    resolve,
    safe_name,
    save,
)
from atelier_mlx.telemetry import device_lock
from atelier_mlx.tune import choose_plan, decide, key, path_for

from .support import HYBRID, MAC, TEXT, HomeTest


class PolicyTests(HomeTest):
    def test_tiled_verification_requires_an_eligible_drafter(self):
        base = policy(HYBRID, MAC)
        self.assertNotIn("tiled_verify", base.public())
        for bad in ("true", 1, None):
            with self.assertRaisesRegex(ValueError, "verifier"):
                replace(base, tiled_verify=bad)
        args = cli.parser().parse_args(
            ["serve", "spec", "--tiled-verify", "--lookup", "5", "--no-profile"]
        )
        with (
            patch("atelier_mlx.cli.Hardware.detect", return_value=MAC),
            patch("atelier_mlx.cli.resolve", return_value=HYBRID) as resolve_model,
            patch("atelier_mlx.cli.require_runtime"),
            patch("atelier_mlx.cli.signal.signal"),
            patch("atelier_mlx.cli.serve") as serve,
            redirect_stdout(io.StringIO()),
        ):
            cli.execute(args)
            self.assertTrue(serve.call_args.args[0].policy.public()["tiled_verify"])
            self.assertEqual(serve.call_args.args[0].policy.lookup, 5)
            for spec in (TEXT, replace(HYBRID, bits=8), replace(HYBRID, draft=None)):
                resolve_model.return_value = spec
                with self.assertRaisesRegex(ValueError, "tiled-verify"):
                    cli.execute(args)
            resolve_model.return_value = HYBRID
            args.block = 2
            with self.assertRaisesRegex(ValueError, "tiled-verify"):
                cli.execute(args)
            serve.assert_called_once()

    def test_native_auto_compaction_is_opt_in(self):
        self.assertFalse(cli.parser().parse_args(["env", "claude"]).agent_context)
        limits = cli.claude_limits(32768, 4096)
        self.assertEqual(limits["CLAUDE_CODE_AUTO_COMPACT_WINDOW"], "100000")
        self.assertEqual(limits["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"], "22")
        tuned = cli.claude_limits(32768, 4096, percent=40)
        self.assertEqual(tuned["CLAUDE_CODE_AUTO_COMPACT_WINDOW"], "100000")
        self.assertEqual(tuned["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"], "40")
        for invalid in (0, -1, 101, True, 34.5, "33"):
            with self.assertRaises(ValueError):
                cli.claude_limits(32768, 4096, percent=invalid)
        with self.assertRaises(ValueError):
            cli.claude_limits(1024, 512)

    def test_verified_native_draft_configuration(self):
        p, d = self.model(True), self.model(draft=True)
        c = json.loads((p / "config.json").read_text())
        c["text_config"].update(
            hidden_size=5120, vocab_size=248320, num_attention_heads=24, num_hidden_layers=64
        )
        (p / "config.json").write_text(json.dumps(c))
        dc = dict(
            architectures=["DFlash2DraftModel"],
            model_type="qwen3",
            hidden_size=5120,
            vocab_size=248320,
            num_hidden_layers=5,
            num_target_layers=64,
            quantization={"bits": 4},
            dflash_config=dict(target_layer_ids=[5, 19, 33, 47, 61], block_size=8, mask_token_id=248070),
        )
        (d / "config.json").write_text(json.dumps(dc))
        spec = Model.inspect("df", p, d)
        self.assertEqual(spec.public()["draft_kind"], "dflash")
        self.assertEqual(spec.widths, (1, 3, 5, 8))
        for change in (
            dict(num_target_layers=32),
            dict(vocab_size=10),
            dict(quantization={"bits": 8}),
            dict(dflash_config={}),
            dict(num_hidden_layers=6),
        ):
            (d / "config.json").write_text(json.dumps({**dc, **change}))
            with self.assertRaises(ValueError):
                Model.inspect("df", p, d)

    def test_hybrid_memory_slope_ignores_recurrent_layers(self):
        txt = Model.inspect("a", self.model())
        viz = Model.inspect("b", self.model(True), self.model(draft=True))
        self.assertEqual(txt.kv_bytes, 4 * 8 * 2 * 32)
        self.assertEqual(viz.kv_bytes, txt.kv_bytes // 4)
        self.assertEqual(viz.size, 2 * txt.size)
        self.assertNotIn("path", viz.public())

    def test_alias_is_private_and_unlink_does_not_delete(self):
        spec = Model.inspect("one", self.model())
        link(spec)
        self.assertEqual(resolve("one"), spec)
        self.assertEqual((self.folder / "models.json").stat().st_mode & 0o777, 0o600)
        with self.assertRaises(ValueError):
            link(Model.inspect("one", self.model(True)))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["unlink", "one"]), 0)
        self.assertTrue(spec.path.is_dir())
        self.assertFalse(registry())
        for name in ("..", "/bad", "old project", "a;b", "x" * 65, "-option"):
            with self.assertRaises(ValueError):
                safe_name(name)

    def test_local_model_inspection_rejects_missing_shard_and_remote_code(self):
        path = self.model()
        with self.assertRaises(ValueError):
            Model.inspect("abc", path, self.model(draft=True))
        idx = path / "model.safetensors.index.json"
        idx.write_text('{"weight_map":{"a":"missing.safetensors"}}')
        with self.assertRaises(ValueError):
            Model.inspect("x", path)
        idx.unlink()
        (path / "tokenizer_config.json").write_text('{"auto_map":{"a":"untrusted"}}')
        with self.assertRaises(ValueError):
            Model.inspect("x", path)

    def test_fake_file_never_matches_public_preset(self):
        with self.assertRaises(ValueError):
            verify_preset("qwen4", self.model())

    def test_defaults_explicit_overrides_and_adaptive_step(self):
        p = policy(HYBRID, MAC)
        self.assertEqual((p.context, p.output, p.block, p.long_block), (32768, 4096, 3, 2))
        self.assertEqual([p.chunk(x) for x in (0, 28672, 40960, 65536)], [768, 512, 256, 128])
        self.assertEqual([p.width(n) for n in (65535, 65536)], [3, 2])
        self.assertEqual(policy(HYBRID, MAC, block=1).width(65536), 1)
        self.assertEqual(policy(TEXT, MAC).width(100), 1)
        self.assertEqual(policy(TEXT, MAC, output=24, prefill=64).chunk(0), 64)
        p.check(p.context - 1, 1)
        for n, cap in ((0, 1), (1, 0), (p.context, 1), (1, p.output + 1)):
            with self.assertRaises(ValueError):
                p.check(n, cap)

    def test_quantized_kv_has_separate_workspace_bound_and_namespace(self):
        full = policy(HYBRID, MAC)
        self.assertNotIn("kv_bits", full.public())
        for bits in (4, 8):
            compressed = replace(full, kv_bits=bits)
            self.assertEqual(compressed.public()["kv_bits"], bits)
            self.assertEqual(compressed.chunk(0), full.chunk(0))
            for start in (4095, 8192, 16384, 32768, 98304, 114687):
                step = compressed.chunk(start)
                self.assertLessEqual(step * (start + step), 4 * 1024**2)
                self.assertLessEqual(step, full.chunk(start))
            args = cli.parser().parse_args(["serve", "spec", "--kv-bits", str(bits)])
            self.assertEqual(args.kv_bits, bits)
        with self.assertRaises(ValueError):
            replace(full, kv_bits=3)

    def test_edit_checkpoint_is_an_explicit_hybrid_option(self):
        default = policy(HYBRID, MAC)
        self.assertFalse(default.cache_edits)
        self.assertNotIn("cache_edits", default.public())
        args = cli.parser().parse_args(["serve", "spec", "--cache-edits", "--no-profile"])
        with (
            patch("atelier_mlx.cli.Hardware.detect", return_value=MAC),
            patch("atelier_mlx.cli.resolve", side_effect=[HYBRID, TEXT]),
            patch("atelier_mlx.cli.require_runtime"),
            patch("atelier_mlx.cli.signal.signal"),
            patch("atelier_mlx.cli.serve") as serve,
        ):
            cli.execute(args)
            self.assertTrue(serve.call_args.args[0].policy.public()["cache_edits"])
            with self.assertRaisesRegex(ValueError, "hybrid"):
                cli.execute(args)
            serve.assert_called_once()

    def test_grouped_attention_is_opt_in_and_has_separate_policy_identity(self):
        baseline = policy(HYBRID, MAC)
        self.assertNotIn("grouped_kv", baseline.public())
        for value in (True, "false", 1):
            with self.assertRaisesRegex(ValueError, "kv-bits"):
                replace(baseline, grouped_kv=value)
        args = cli.parser().parse_args(["serve", "spec", "--grouped-kv", "--no-profile"])
        with (
            patch("atelier_mlx.cli.Hardware.detect", return_value=MAC),
            patch("atelier_mlx.cli.resolve", return_value=HYBRID),
            patch("atelier_mlx.cli.require_runtime"),
            patch("atelier_mlx.cli.signal.signal"),
            patch("atelier_mlx.cli.serve") as serve,
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(ValueError, "kv-bits"):
                cli.execute(args)
            serve.assert_not_called()
            for bits in (4, 8):
                args.kv_bits = bits
                cli.execute(args)
                self.assertTrue(serve.call_args.args[0].policy.public()["grouped_kv"])

    def test_memory_and_unsupported_policy_guards(self):
        for kw in (dict(context=1000000), dict(block=2), dict(output=33000), dict(prefill=2)):
            with self.assertRaises(ValueError):
                policy(TEXT, MAC, **kw)
        with self.assertRaises(ValueError):
            policy(HYBRID, replace(MAC, memory=16 * GIB))
        with self.assertRaises(ValueError):
            require_runtime(TEXT, replace(MAC, supported=False))
        with (
            patch("atelier_mlx.config.pressure", return_value=2),
            patch("atelier_mlx.config.packages", return_value=VERSIONS),
        ):
            with self.assertRaisesRegex(ValueError, "pressure"):
                require_runtime(TEXT, MAC)

    def test_lock_excludes_other_processes_in_this_home(self):
        with device_lock():
            with self.assertRaises(ValueError), device_lock():
                self.fail("granted second lock")
        with device_lock():
            pass

    def test_doctor_works_without_live_dependencies(self):
        link(Model.inspect("fixture", self.model()))
        out = io.StringIO()
        with redirect_stdout(out), patch("atelier_mlx.cli.packages", return_value={}):
            self.assertEqual(cli.main(["doctor", "--json"]), 0)
        model = json.loads(out.getvalue())["models"][0]
        self.assertEqual(model["alias"], "fixture")
        self.assertNotIn(str(self.folder), out.getvalue())
        with redirect_stderr(io.StringIO()):
            self.assertNotEqual(cli.main(["report", "not-a-run"]), 0)


class TuningTests(HomeTest):
    @staticmethod
    def windows(candidate=(9.0, 9.0), same=True):
        return [
            dict(
                load=k,
                option=opt,
                seconds=10.0 if opt == 1 else candidate[i],
                ttft_s=1.0,
                output=18,
                same=opt == 1 or same,
                pressure=1,
                decode_tps=10,
            )
            for i, k in enumerate(["table", "code"])
            for opt in [1, 2]
            for _ in range(2)
        ]

    def test_selection_requires_all_output_matches_and_no_slow_workload(self):
        self.assertEqual(decide(self.windows(), [1, 2])[0], 2)
        for bad in (self.windows((9.9, 9.8)), self.windows((5.0, 10.1)), self.windows(same=False)):
            self.assertEqual(decide(bad, [1, 2])[0], 1)
        bad = self.windows()
        bad[0]["pressure"] = 2
        with self.assertRaises(ValueError):
            decide(bad, [1, 2])
        with self.assertRaises(ValueError):
            decide(self.windows()[:4], [1, 2])

    def test_profile_expires_and_never_overrides_explicit_choice(self):
        save(path_for(HYBRID), dict(key=key(HYBRID, MAC), axis="block", pick=1))
        p, chosen = choose_plan(HYBRID, MAC)
        self.assertIsNotNone(chosen)
        self.assertEqual((p.block, p.long_block), (1, 2))
        self.assertEqual(choose_plan(HYBRID, MAC, block=2)[0].block, 2)
        self.assertIsNone(choose_plan(HYBRID, MAC, auto=False)[1])
        self.assertIsNone(choose_plan(replace(HYBRID, identity="modified"), MAC)[1])
        self.assertIsNone(choose_plan(HYBRID, replace(MAC, chip="another"))[1])
