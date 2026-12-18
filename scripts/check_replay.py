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
    for key, count in (("reasoning_prefixes", 83), ("answer_prefixes", 32)):
        parts = trace[key]
        assert len(parts) == count and parts[0]
        assert all(
            s.startswith(prev) and s != prev for prev, s in zip(parts, parts[1:])
        )
    steps = trace["steps_s"]
    if name == "replay":
        assert round(83 / sum(steps[:83]), 2) == 5.01
        assert round(32 / sum(steps[84:-1]), 2) == 5.10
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
