"""Optional offline UI test. Requires Playwright and a local Chromium."""

import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

from atelier_mlx.bench import summarize
from atelier_mlx.capacity import layouts_for
from atelier_mlx.report import demo, export
from benchmarks.replay27 import snapshot as agent_runs
from benchmarks.replay_native import snapshot as native_runs


def run():
    with TemporaryDirectory() as temp, sync_playwright() as api:
        fixture = demo()
        fixture["info"]["startup"] = dict(load_s=3.72, warmup_s=1.12, ready_s=4.91)
        fixture["info"].update(
            standby_after=180,
            start_standby=True,
            counter_ready_s=0.82,
            wake_floor_mib=17587,
            unloads=2,
            reloads=2,
            standby_freed_mib=16384,
            standby_active_mib=0,
            standby_counts=4,
            host_reuses=2,
            pressure_parks=1,
            last_park="swap",
            reserve_mib=1024,
            room_refusals=1,
            deferred_loads=1,
            max_identical_rounds=4,
            repeat_refusals=2,
            max_failed_rounds=3,
            failed_refusals=3,
        )
        fixture["info"]["policy"].update(
            compact_tools=True,
            keep_symbols=True,
            follow_lines=True,
            warm_lines=True,
            trim_excerpts=True,
            hot_mib=768,
            kv_bits=8,
            tiled_verify=True,
        )
        fixture["info"]["budget"] = layouts_for(65536, 153944064, 32768, 4096, 768)
        fixture["rows"][-2].update(output_limit=1, tool_rejected=1)
        for i, row in enumerate(fixture["rows"]):
            row["wait_s"] = 0.36 if i % 3 else 0.11
        last = fixture["rows"][-1]
        last.update(
            headroom=32768 - last["input"] - 512,
            requested_output=512,
            tool_errors=1,
            tool_results=3,
            repeated_batches=3,
            identical_rounds=2,
            failed_rounds=1,
            request_floor_mib=1188,
            credited_mib=32,
            prefill_checks=14,
            prefill_interval_s=0.3247,
            reserve_trim=1,
            reserve_freed_mib=147,
            compacted=1,
            excerpts=6,
            trimmed_excerpts=3,
            trim_saved=104,
            indexed_excerpts=1,
            symbol_lines=1,
            source_lines=1,
            recalled_lines=1,
            recall_tokens=13,
            recall_suffix=1432,
            tiled_calls=512,
            gdn_blocks=96,
            gdn_replays=48,
            aligned_replay=49,
            wait_s=0.87,
            disk_cut_saved=1,
            disk_cut_restored=1,
            saved_tokens=600,
            tool_anchor=1620,
            trim_anchor=960,
            disk_trim_saved=960,
            disk_tool_hit=1250,
            cache_mib=622.5,
            kv_mib=182.5,
            recurrent_mib=440,
            kv_capacity=2920,
            checkpoints=3,
            hot_hit=1,
            idle_mib=271,
            park_saved_mib=120,
            parked_prefix=1536,
            visual_mib=5.5,
            park_anchor=1920,
            tokenizer_reused=2500,
            disk_live=767,
            disk_avoided_mib=107.86,
            disk_parts=2,
            disk_skipped_parts=1,
        )
        combined = median(r["wait_s"] + r["ttft_s"] for r in fixture["rows"])
        elapsed = sum(r["wait_s"] + r["ttft_s"] + r["decode_s"] for r in fixture["rows"])
        slowest = max(fixture["rows"], key=lambda r: r["decode_s"])["id"]
        archive = export(fixture, Path(temp) / "preview.html")
        interrupted = demo()
        interrupted["info"]["loading"] = dict(done=24, layers=64)
        interrupted["rows"][1]["status"] = 499
        interrupted["rows"][2].pop("reused")
        interrupted["rows"][3].pop("prepare_s")
        interrupted["rows"][4].pop("wait_s")
        partial = export(interrupted, Path(temp) / "partial.html")
        fixture["info"].update(
            resident=dict(cache_mib=0, idle_mib=0, checkpoints=0, kv_mib=0, recurrent_mib=0),
            expiry_evicted_mib=899,
            cache_resets=1,
        )
        expired = export(fixture, Path(temp) / "expired.html")
        fixture["info"].pop("budget")  # Old schema-1 archive.
        fixture["rows"] = fixture["rows"][:4]
        fixture["rows"][0].pop("wait_s")
        for row, case in zip(fixture["rows"], ("cold", "repeat", "suffix", "control"), strict=True):
            row.update(scenario=case, input=4096, output=96, exact=1)
            if case in ("cold", "control"):
                row["reused"] = 0
        fixture["info"]["benchmark"] = summarize(fixture["rows"], stable=False)
        fixture.update(
            state="replay", total=4, system=dict(pressure=1, peak_pressure=2, timing_unstable=True)
        )
        noisy = export(fixture, Path(temp) / "noisy.html")
        measured = export(agent_runs(), Path(temp) / "measured.html")
        native = export(native_runs(), Path(temp) / "native.html")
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
            assert "首字中位 · 含排队" in page.locator("#summary").inner_text()
            assert f"{combined:.2f}" in page.locator("#summary .num").nth(1).inner_text()
            assert f"{elapsed:.2f} s" in page.locator("#costTotal").inner_text()
            assert page.locator("#costBar i").count() == 4
            assert "等待执行" in page.locator("#costLabels").inner_text()
            assert "预填充及首字" in page.locator("#costLabels").inner_text()
            assert "后续解码" in page.locator("#slowStage").inner_text()
            page.locator("#slowStage").click()
            assert f"#{slowest:03d}" in page.locator("#currentTitle").inner_text()
            page.locator("#latest").click()
            page.locator("#timings").screenshot(path=files / f"time-{w}.png")
            page.evaluate("window.scrollTo(0, 0)")
            page.screenshot(path=files / f"demo-{w}.png")
            page.locator("#theme").click()
            for metric in ("reuse", "ttft_s", "new_input", "peak_mib", "decode_tps"):
                page.locator(f'[data-metric="{metric}"]').click()
                assert page.locator("#chart circle").count() >= 20
                assert page.locator('[data-series="engine"]').count() == (metric == "ttft_s")
                assert page.locator('[data-series="input"]').count() == (metric == "new_input")
                if metric == "new_input":
                    assert "新算输入" in page.locator("#scale").inner_text()
                    page.locator("#chart").press("ArrowLeft")
                    page.locator("#chart").press("ArrowRight")
                    tip = page.locator("#tip").inner_text()
                    assert "221 token" in tip and "总输入 8,192" in tip and "摘录" in tip
                    page.screenshot(path=files / f"compute-{w}.png")
                    fits()
                if metric == "ttft_s":
                    assert "含排队" in page.locator("#scale").inner_text()
                    page.locator("#chart").press("ArrowLeft")
                    assert "引擎" in page.locator("#tip").inner_text()
                    page.screenshot(path=files / f"queue-{w}.png")
                    page.locator("#chart").press("ArrowRight")
                    fits()
            page.locator("#chart").press("ArrowLeft")
            page.locator("#chart").press("Enter")
            assert "#020" in page.locator("#currentTitle").inner_text()
            assert "需计算" in page.locator("#detail").inner_text()
            page.locator("#all").click()
            page.locator("#filter").select_option("image")
            assert 0 < page.locator("#table tr[data-id]").count() < 21
            fits()
            page.locator("#table tr[data-id] button").first.click()
            page.locator("#latest").click()
            page.locator("[data-screen=memory]").click()
            assert page.locator(".mem-flow").count() == 21
            assert "622" not in page.locator("#residentUse .amount").inner_text()
            assert "899" in page.locator("#residentUse .amount").inner_text()
            assert "图像特征及网格" in page.locator("#residentUse").inner_text()
            assert "CPU 跳过分词" in page.locator("#windowUse").inner_text()
            assert "摘录" in page.locator(".mem-flow").first.inner_text()
            assert "历史含 1 条工具报错" in page.locator(".mem-flow").first.inner_text()
            assert "换出增长" in page.locator("#residentUse").inner_text()
            assert "沿用分词器" in page.locator("#residentUse").inner_text()
            assert "精确复用" in page.locator("#windowUse").inner_text()
            assert "输出用尽" in page.locator(".mem-flow").nth(1).inner_text()
            assert "工具未解析" in page.locator(".mem-flow").nth(1).inner_text()
            assert "8 位 · 有损" in page.locator("#residentUse").inner_text()
            assert "22,937" in page.locator("#budgetHint").inner_text()
            assert "1,528.4 MiB" in page.locator(".plan-band.chosen").inner_text()
            assert "当前" in page.locator(".plan-band.chosen").inner_text()
            page.locator("#planCopies").select_option("1")
            page.locator("#planRows").press("Home")
            assert "256 token" in page.locator("#planValue").inner_text()
            assert "155.3 MiB" in page.locator(".plan-band.chosen").inner_text()
            page.locator("#planRows").press("End")
            page.locator("#planCopies").select_option("3")
            fits()
            page.locator("#projectedUse").screenshot(path=files / f"capacity-{w}.png")
            page.evaluate("window.scrollTo(0,0)")
            page.screenshot(path=files / f"memory-{w}.png")
            page.locator(".mem-flow").first.click()
            assert "工具快照目标" in page.locator("#detail").inner_text()
            assert "其中客户端标记失败" in page.locator("#detail").inner_text()
            assert "末尾相同工具参数" in page.locator("#detail").inner_text()
            assert "其中回复和回执也相同" in page.locator("#detail").inner_text()
            assert "末尾工具全部报错" in page.locator("#detail").inner_text()
            assert "已验证前缀抵扣" in page.locator("#detail").inner_text()
            assert "免读快照" in page.locator("#detail").inner_text()
            assert "分块对齐重算" in page.locator("#detail").inner_text()
            assert "107.9 MiB" in page.locator("#detail").inner_text()
            assert "沿用摘录位置" in page.locator("#detail").inner_text()
            assert "摘录匹配代码标识符" in page.locator("#detail").inner_text()
            assert "摘录匹配文件行号" in page.locator("#detail").inner_text()
            assert "追问补回历史源码" in page.locator("#detail").inner_text()
            assert "预填充层间检查" in page.locator("#detail").inner_text()
            assert "预填充最长连续计算" in page.locator("#detail").inner_text()
            assert "预留不足时回收缓存" in page.locator("#detail").inner_text()
            assert "相对原摘录变化的后缀" in page.locator("#detail").inner_text()
            assert "3 条在用 · 本次节省 104 token" in page.locator("#detail").inner_text()
            assert "旧摘录快照目标" in page.locator("#detail").inner_text()
            assert "分块投影" in page.locator("#detail").inner_text()
            assert "48 / 96" in page.locator("#detail").inner_text()
            assert "SSD 旧摘录前缀写入" in page.locator("#detail").inner_text()
            assert "SSD 工具分叉恢复" in page.locator("#detail").inner_text()
            assert "入队到首 token" in page.locator("#detail").inner_text()
            assert "SSD 摘录边界" in page.locator("#detail").inner_text()
            assert "已核验并恢复" in page.locator("#detail").inner_text()
            page.locator("[data-screen=history]").click()
            for option in ("hot", "compact"):
                page.locator("#filter").select_option(option)
                assert page.locator("#table tr[data-id]").count() == 1
            page.locator("[data-screen=tuning]").click()
            assert "MTP" in page.locator("#config").inner_text()
            assert "二次缩短旧摘录" in page.locator("#config").inner_text()
            assert "重复往返拦截" in page.locator("#config").inner_text()
            assert "连续报错拦截" in page.locator("#config").inner_text()
            assert "追问历史行号" in page.locator("#config").inner_text()
            assert "提前保留源码行" in page.locator("#config").inner_text()
            assert "34.0 KiB" in page.locator("#config").inner_text()
            assert "4.91 s" in page.locator("#config").inner_text()
            assert "闲置卸载权重" in page.locator("#config").inner_text()
            assert "加载中退回待机" in page.locator("#config").inner_text()
            fits()
            page.locator("[data-screen=overview]").click()
            page.screenshot(path=files / f"dark-{w}.png")
            page.goto(partial.as_uri())
            assert page.locator("#costBar i").count() == 2
            assert "20 次成功请求" in page.locator("#costTotal").inner_text()
            assert "实际新算" not in page.locator("#costTotal").inner_text()
            assert "引擎首字" in page.locator("#costLabels").inner_text()
            page.locator("[data-metric=new_input]").click()
            path = page.locator('[data-series="input"]').get_attribute("d")
            assert path.count("M") == 2 and path.count("L") == 17
            assert "NaN" not in path
            page.locator("[data-screen=tuning]").click()
            assert "已加载解码层" in page.locator("#config").inner_text()
            assert "24 / 64" in page.locator("#config").inner_text()
            fits()
            page.goto(expired.as_uri())
            page.locator("[data-screen=memory]").click()
            assert "记录结束时" in page.locator("#residentUse").inner_text()
            assert page.locator("#residentUse .amount").inner_text().startswith("0")
            assert "899" in page.locator("#residentUse").inner_text()
            assert "待机期间 CPU 计数" in page.locator("#residentUse").inner_text()
            fits()
            page.goto(noisy.as_uri())
            page.locator("#warning").wait_for()
            assert "首字中位 · 引擎" in page.locator("#summary").inner_text()
            assert page.locator("#costBar i").count() == 3
            page.locator("[data-metric=ttft_s]").click()
            assert "引擎首字" in page.locator("#scale").inner_text()
            assert page.locator('[data-series="engine"]').count() == 0
            assert "不报告加速比" in page.locator("#warning").inner_text()
            assert page.locator("#benchmark").inner_text().count("不报告加速比") == 2
            assert "采样峰值压力" in page.locator("#system").inner_text()
            page.locator("[data-screen=memory]").click()
            assert page.locator("#projectedUse").is_hidden()
            fits()
            page.goto(measured.as_uri())
            assert page.locator("#runs button").count() == 5
            assert "1,764" in page.locator("#finding").inner_text()
            assert "1,764" in page.locator("#costTotal").inner_text()
            assert "#013" in page.locator("#currentTitle").inner_text()
            assert "交接后" in page.locator("#detail").inner_text()
            assert "新算输入" in page.locator("#scale").inner_text()
            assert page.locator('#chart [data-change="交接"]').count() == 1
            page.locator("#chart").press("ArrowLeft")
            page.locator("#chart").press("ArrowRight")
            tip = page.locator("#tip").inner_text()
            assert "交接" in tip and "163 token" in tip and "总输入 615" in tip
            page.locator("#chart").press("Escape")
            fits()
            page.screenshot(path=files / f"agent-{w}.png")
            page.locator("[data-screen=memory]").click()
            for i, count in enumerate((1, 3, 0)):
                page.locator("#runs button").nth(i).click()
                assert page.locator(".mem-flow").filter(has_text="交接后").count() == count
                fits()
            assert "未完成" in page.locator("#finding").inner_text()
            page.locator("#runs button").nth(3).click()
            assert page.locator(".mem-flow").count() == 7
            assert "320.0" in page.locator("#residentUse").inner_text()
            page.locator("[data-screen=overview]").click()
            assert "#003" in page.locator("#currentTitle").inner_text()
            assert "0.054 秒" in page.locator("#finding").inner_text()
            fits()
            page.screenshot(path=files / f"return-{w}.png")
            page.locator("#runs button").nth(4).click()
            assert "13.973 秒" in page.locator("#finding").inner_text()
            assert "回到原项目" in page.locator("#detail").inner_text()
            fits()
            page.goto(native.as_uri())
            buttons = page.locator("#runs button")
            assert buttons.count() == 12
            assert "109.13" in page.locator("#finding").inner_text()
            assert "引擎耗时" in page.locator("#scale").inner_text()
            assert "最近 7 次请求" in page.locator("#chartNote").inner_text()
            fits()
            buttons.nth(1).click()
            assert "131.59" in page.locator("#finding").inner_text()
            assert "竖线" in page.locator("#chartNote").inner_text()
            assert page.locator('#chart [data-change="摘要"]').count() == 2
            assert "输出达上限" in page.locator("#phase").inner_text()
            assert "1 次达上限" in page.locator("#summary").inner_text()
            assert "缓存合计" in page.locator("#detail").inner_text()
            assert "客户端摘要" in page.locator("#detail").inner_text()
            assert "工单号" in page.locator("#detail").inner_text()
            fits()
            page.screenshot(path=files / f"native-{w}.png")
            buttons.nth(3).click()
            assert page.locator('#chart [data-change="摘要"]').count() == 3
            assert "未返回工单号" in page.locator("#finding").inner_text()
            page.locator("[data-screen=memory]").click()
            assert page.locator(".mem-flow").filter(has_text="输入无工单号").count() == 5
            assert "NaN" not in page.locator("body").inner_text()
            fits()
            buttons.nth(10).click()
            assert page.locator(".mem-flow").filter(has_text="新会话").count() == 1
            page.locator("[data-screen=overview]").click()
            assert "2/4 → 3/4" in page.locator("#finding").inner_text()
            assert "新会话" in page.locator("#detail").inner_text()
            assert page.locator('#chart [data-change="新会话"]').count() == 1
            page.locator('[data-metric="new_input"]').click()
            assert "新算输入" in page.locator("#scale").inner_text()
            page.locator('[data-metric="seconds"]').click()
            assert "引擎耗时" in page.locator("#scale").inner_text()
            assert "undefined" not in page.locator("body").inner_text()
            fits()
            assert not problems, problems
            page.close()
            print("pass", w, h)
        browser.close()


if __name__ == "__main__":
    run()
