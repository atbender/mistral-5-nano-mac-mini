"""Validate complete runs and compare exact output IDs against the corresponding baseline."""

import csv
import json
import sys
from pathlib import Path

folder = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parents[1] / "benchmarks"
)
trials = {}
for path in sorted(folder.glob("*.jsonl")):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    header, end = rows[0], rows[-1]
    steps = [r for r in rows if "step" in r]
    assert end["finished"] and end["decode_tokens"] == len(steps), path
    assert end["ids"] == [rows[1]["first_token"]] + [s["id"] for s in steps], path
    assert end["decode"]["routes"] == len(steps) * 28 * 10, path
    assert abs(len(steps) / end["seconds"] - end["tok_s"]) < 0.001, path
    trials[path.stem] = header, end, steps

summary = []
for name, (header, end, steps) in trials.items():
    base = trials["math_base" if name.startswith("math_") else "sky_base"]
    assert header["options"]["prompt"] == base[0]["options"]["prompt"]
    ids = end["ids"]
    start = ids.index(35) + 1 if 34 in ids else 0
    same = ids == base[1]["ids"]
    fmt = header.get("expert_format", "mxfp4")
    if fmt == "mxfp4" and not same:
        print(f"{name} differs from baseline", file=sys.stderr)
    summary.append(
        {
            "run": name,
            "experts": fmt,
            "input_tokens": header["prompt_tokens"],
            "generated": len(ids),
            "decode_tokens": len(steps),
            "decode_s": end["seconds"],
            "tok_s": end["tok_s"],
            "load_s": header["load_s"],
            "ttft_s": end["ttft_s"],
            "first_answer_s": round(
                end["ttft_s"] + sum(s["seconds"] for s in steps[:start]), 3
            ),
            "mlx_peak_MB": end["mlx_peak_MB"],
            "maxrss_MB": end["maxrss_MB"],
            "equal_ids": same,
            "answer": end["text"],
        }
    )
out = csv.DictWriter(sys.stdout, fieldnames=list(summary[0]), lineterminator="\n")
out.writeheader()
out.writerows(summary)
