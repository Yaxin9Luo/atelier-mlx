"""A self-contained, offline view. No raw content or remote web assets."""

from __future__ import annotations

from pathlib import Path

from .capacity import layouts_for
from .config import MIB, home, private_dir
from .protocol import CHAT, MESSAGE, RESPONSES, compact
from .server import ASSETS
from .telemetry import run_id


def demo():
    # Deliberately synthetic, including times and model label.
    stamp = 1798761600
    rows = []
    sequence = [
        (720, 0, 80, 30.3, 4.0),
        (840, 696, 152, 27.2, 0.94),
        (1398, 945, 120, 32.1, 1.76),
        (1556, 1450, 84, 29.8, 0.64),
        (2065, 1524, 306, 26.7, 3.7),
        (2450, 2243, 221, 31.3, 1.2),
        (2824, 2300, 146, 32.9, 3.2),
        (3230, 2760, 64, 29.1, 2.6),
        (3456, 3230, 96, 28.0, 1.32),
        (3920, 3500, 163, 24.6, 2.75),
        (4588, 3852, 188, 28.1, 4.29),
        (4810, 4560, 223, 32.1, 1.44),
        (5220, 4961, 68, 30.0, 1.55),
        (5490, 5281, 165, 27.7, 1.01),
        (5780, 5534, 77, 26.3, 1.46),
        (6127, 4010, 207, 23.7, 9.23),
        (6512, 6065, 245, 27.8, 2.25),
        (7042, 6608, 181, 29.5, 2.07),
        (7430, 7036, 94, 28.3, 2.16),
        (7805, 7502, 215, 31.8, 1.68),
        (8192, 7971, 192, 30.7, 1.03),
    ]
    for i, (n, hit, out, rate, ttft) in enumerate(sequence, 1):
        decode = round((out - 1) / rate, 4)
        img = (i % 3) + 1 if i % 5 == 0 or i == 21 else 0
        rows.append(
            dict(
                id=i,
                at=stamp,
                seconds=round(ttft + decode, 4),
                wait_s=0.004,
                ttft_s=ttft,
                prepare_s=0.05 if not img else 0.31,
                decode_s=decode,
                input=n,
                reused=hit,
                common=hit,
                output=out,
                decode_tps=rate,
                block=3,
                step=768,
                images=img,
                image_hits=max(img - 1, 0),
                image_runs=int(img > 0),
                peak_mib=16680 + n // 12,
                active_mib=15800 + n // 16,
                calls=int(i % 3 == 1),
                tool_results=int(i % 3 == 2),
                proposed=out,
                accepted=int(out * 0.76),
                status=200,
                phase="done",
                cache=("cold" if not hit else "rewind" if i in (5, 16) else "append"),
                mode="off",
                route=(MESSAGE, CHAT, RESPONSES)[i // 7 % 3],
            )
        )
        stamp += ttft + decode + 1
    return dict(
        info=dict(
            schema=1,
            id="demo",
            since=rows[0]["at"],
            mode="off",
            capacity=3,
            tuned=False,
            model=dict(
                alias="Qwen 27B",
                family="qwen3_5",
                bits=4,
                context=262144,
                kv_bytes=65536,
                vision=True,
                draft=True,
            ),
            hardware=dict(chip="Apple Silicon", memory_gib=36),
            budget=layouts_for(65536, int(146.8125 * MIB), 32768, 4096, 0),
            policy=dict(context=32768, output=4096, prefill=768, block=3, long_block=2, threshold=65536),
        ),
        state="demo",
        waiting=0,
        current=None,
        total=len(rows),
        rows=rows,
        system=dict(pressure=1, gpu=72, gpu_mib=18292, swap_mib=0),
        record=False,
        write_error=False,
    )


def standalone(data):
    def asset(name):
        return (ASSETS / name).read_text(encoding="utf-8")

    source = asset("index.html")
    source = source.replace(
        '<link rel="stylesheet" href="/app.css">', "<style>" + asset("app.css") + "</style>"
    )
    text = compact(data).replace("<", "\\u003c").replace("&", "\\u0026")
    script = (
        '<script type="application/json" id="snapshot">'
        + text
        + "</script><script>"
        + asset("app.js")
        + "</script>"
    )
    return source.replace('<script src="/app.js"></script>', script)


def export(data, path=None):
    if path is None:
        private_dir(home())
        folder = private_dir(home() / "reports")
        path = folder / (data["info"]["id"] + "-" + run_id() + ".html")
    path = Path(path).expanduser().absolute()
    if path.suffix.lower() != ".html":
        raise ValueError("Specify an .html output file")
    content = standalone(data)
    with path.open("x", encoding="utf-8") as f:
        path.chmod(0o600)
        f.write(content)
    return path
