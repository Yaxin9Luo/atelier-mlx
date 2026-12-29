"""Optional offline UI test. Requires Playwright and a local Chromium."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

from atelier_mlx.report import demo, export


def run():
    with TemporaryDirectory() as temp, sync_playwright() as api:
        archive = export(demo(), Path(temp) / "preview.html")
        browser = api.chromium.launch(executable_path=os.environ.get("ATELIER_BROWSER"))
        files = Path(".local")
        files.mkdir(exist_ok=True)
        for w, h in [(1400, 1050), (390, 875), (320, 780), (768, 960)]:
            page = browser.new_page(viewport=dict(width=w, height=h))
            problems = []
            page.on("pageerror", lambda e, problems=problems: problems.append(str(e)))
            page.on(
                "request",
                lambda r, problems=problems: (
                    problems.append("unexpected network") if r.url.startswith("http") else None
                ),
            )
            page.goto(archive.as_uri())
            page.set_default_timeout(6000)
            assert not problems, problems
            page.locator("#chart svg circle").first.wait_for()

            def fits(page=page, w=w):
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), w

            fits()
            page.screenshot(path=files / f"demo-{w}.png")
            page.locator("#theme").click()
            for metric in ("reuse", "ttft_s", "peak_mib", "decode_tps"):
                page.locator(f'[data-metric="{metric}"]').click()
                assert page.locator("#chart circle").count() >= 20
            page.locator("#chart").press("ArrowLeft")
            page.locator("#chart").press("Enter")
            assert "#020" in page.locator("#currentTitle").inner_text()
            page.locator("#all").click()
            page.locator("#filter").select_option("image")
            assert 0 < page.locator("#table tr[data-id]").count() < 21
            fits()
            page.locator("#table tr[data-id] button").first.click()
            page.locator("#latest").click()
            page.locator("[data-screen=tuning]").click()
            assert "MTP" in page.locator("#config").inner_text()
            fits()
            page.locator("[data-screen=overview]").click()
            page.screenshot(path=files / f"dark-{w}.png")
            assert not problems, problems
            page.close()
            print("pass", w, h)
        browser.close()


if __name__ == "__main__":
    run()
