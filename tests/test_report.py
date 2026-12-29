import json

from atelier_mlx.protocol import CHAT
from atelier_mlx.report import demo, export, standalone
from atelier_mlx.server import Job
from atelier_mlx.telemetry import Monitor, load_run, sanitize

from .support import HomeTest, request


class ReportTests(HomeTest):
    def test_allowlist_is_typed_and_redacts_free_form_content(self):
        metrics = {"input": 4, "phase": "prefill", "wait_s": 0.02}
        raw = dict(
            metrics,
            prompt="private",
            count="private",
            tool_results=False,
            route="invalid",
            output=-1,
            accepted=float("nan"),
            tool_name="anything",
        )
        self.assertEqual(sanitize(raw), metrics)

    def test_bounded_log_latest_and_default_html_are_private(self):
        m = Monitor({"model": {"alias": "test"}}, limit=2)
        for _ in range(3):
            m.begin(Job(request(), CHAT))
            m.finalize(200, phase="done", input=5, output=2, text="not-for-storage")
        data = load_run("latest")
        self.assertEqual(data["total"], 3)
        self.assertEqual([r["id"] for r in data["rows"]], [2, 3])
        self.assertNotIn("not-for-storage", json.dumps(data))
        self.assertEqual(m.file.stat().st_mode & 0o777, 0o600)
        report = export(data)
        self.assertEqual(report.stat().st_mode & 0o777, 0o600)
        self.assertEqual(report.parent, self.folder / "reports")

    def test_no_overwrite_or_inline_html_injection(self):
        data = demo()
        data["info"]["model"]["alias"] = "</script><script>alert(1)</script>"
        rendered = standalone(data)
        self.assertNotIn(data["info"]["model"]["alias"], rendered)
        self.assertIn("模拟数据", rendered)
        self.assertNotIn('src="/app.js"', rendered)
        self.assertNotIn('href="/app.css"', rendered)
        path = export(data, self.folder / "demo.html")
        with self.assertRaises(FileExistsError):
            export(data, path)
        with self.assertRaises(ValueError):
            export(data, self.folder / "demo.txt")
