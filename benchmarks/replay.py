"""Recompute the published 4B measurements without a model, MLX or a server."""

from __future__ import annotations

import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from atelier_mlx.bench import summarize
from atelier_mlx.protocol import CHAT
from atelier_mlx.report import export

ROOT = Path(__file__).resolve().parent
ORDER = ("cold", "repeat", "suffix", "control")


def measurements():
    with (ROOT / "m4-max-qwen3-4b.csv").open(encoding="utf-8", newline="") as f:
        rows = []
        for index, entry in enumerate(csv.DictReader(f)):
            case = ORDER[index % 4]
            if int(entry["lap"]) != index // 4 + 1 or entry["scenario"] != case:
                raise ValueError(f"Out-of-order pair at sample {index + 1}")
            row = {k: int(entry[k]) for k in ("input", "reused", "output")}
            for k in ("ttft_s", "decode_s", "seconds", "visible_s", "decode_tps", "peak_mib"):
                row[k] = float(entry[k])
                if not isfinite(row[k]) or row[k] <= 0:
                    raise ValueError(f"Invalid {k} at sample {index + 1}")
            if not isclose(row["ttft_s"] + row["decode_s"], row["seconds"], abs_tol=0.00002):
                raise ValueError(f"Inconsistent timing at sample {index + 1}")
            if not 0 <= row["reused"] < row["input"]:
                raise ValueError(f"Invalid prefix at sample {index + 1}")
            if case in ("repeat", "suffix"):
                if entry["exact"] not in ("0", "1"):
                    raise ValueError("Missing token agreement flag")
                row["exact"] = int(entry["exact"])
            row.update(
                scenario=case,
                id=index + 1,
                mode="off",
                route=CHAT,
                status=200,
                phase="done",
                cache="rewind" if row["reused"] else "cold",
                wait_s=0,
                step=512,
                block=1,
            )
            rows.append(row)
    if not rows or len(rows) % 4:
        raise ValueError("Missing measurement or incomplete lap")
    return rows


def snapshot():
    rows = measurements()
    info = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    info.update(schema=1, id="m4-max-qwen3-4b", capacity=0, benchmark=summarize(rows))
    return dict(
        info=info,
        rows=rows,
        total=len(rows),
        state="replay",
        waiting=0,
        current=None,
        record=False,
        write_error=False,
        system=dict(pressure=1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open", action="store_true", help="Export and open an offline replay")
    parser.add_argument("--out", type=Path, help="Write a new self-contained .html file")
    args = parser.parse_args()
    data = snapshot()
    print("Qwen3 4B on M4 Max | synthetic input | medians in seconds | empty cache -> reuse")
    for item, reference in zip(data["info"]["benchmark"], ("cold", "control"), strict=True):
        case = item["scenario"]
        totals = [
            median(r["seconds"] for r in data["rows"] if r["scenario"] == s) for s in (reference, case)
        ]
        ratio = f"{item['overall']:.2f}x" if item["valid"] else "withheld"
        print(
            f"{case:6}  TTFT {item['cold_s']:.3f} -> {item['warm_s']:.3f}  "
            f"total {totals[0]:.3f} -> {totals[1]:.3f}  "
            f"paired speedup {ratio}  exact {item['matched']}/{item['count']}"
        )
    if args.out or args.open:
        path = export(data, args.out)
        print(path)
        if args.open:
            import webbrowser

            webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
