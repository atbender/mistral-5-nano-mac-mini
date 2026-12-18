"""Check the published traces against the single-sequence baseline without MLX."""

from pathlib import Path
import json
import math

folder = Path(__file__).resolve().parents[1] / "benchmarks"
base = json.loads((folder / "sky_base.jsonl").read_text().splitlines()[-1])
for name in ("first", "replay"):
    trace = json.loads((folder / f"{name}.json").read_text())
    r = trace["result"]
    ids = r["ids"]
    assert ids == base["ids"] and r["finished"]
    assert trace["answer_prefixes"][-1] == r["text"] == base["text"]
    assert ids[0] == 34 and ids.index(35) == 84 and len(ids) == 118
    assert len(trace["answer_prefixes"]) == len(ids) - 86
    steps = trace["steps_s"]
    assert len(steps) == len(ids) - 1 == r["decode_tokens"]
    assert math.isclose(sum(steps), r["seconds"], abs_tol=0.006)
    assert math.isclose(len(steps) / r["seconds"], r["tok_s"], abs_tol=0.0001)
    times, reads = zip(*trace["layer_reads_ms"])
    assert (
        list(times) == sorted(times)
        and times[-1] / 1000 < r["ttft_s"] + r["seconds"] + 0.01
    )
    assert sum(reads[:112]) == r["prefill"]["reads"]
    assert len(reads[112:]) == 28 * len(steps) and set(reads[112:]) == {10}
    assert sum(reads[112:]) == r["decode"]["reads"]
    print(
        name,
        r["tok_s"],
        "tok/s,",
        len(ids),
        "matching tokens,",
        len(times),
        "routed layer visits",
    )
