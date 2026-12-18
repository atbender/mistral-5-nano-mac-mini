"""Record host-side layer completions and token timings. Run from the repo root."""

import json
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "fast")]
import run
import stream

prompt = "Explain in two sentences why the sky is blue. Use simple language."
sys.argv = [
    "run_fast.py",
    "--threads",
    "10",
    "--chunk",
    "8",
    "--zero",
    "--overlap",
    "--tokens",
    "224",
    "--prompt",
    prompt,
]
events = []
original_load = stream.Reader.load


def load(self, fd, cache, ids):
    result = original_load(self, fd, cache, ids)
    events.append((time.perf_counter(), len(ids)))
    return result


stream.Reader.load = load

rows = []


def collect(**row):
    rows.append(row)
    if "first_token" in row:
        global origin
        origin = time.perf_counter() - row["ttft_s"]
    if "trial" in row:
        assert row["finished"]
        tok = run.MistralTokenizer.from_file(
            "raw/tekken.json"
        ).instruct_tokenizer.tokenizer
        ids = row["ids"]
        begin = ids.index(35) + 1
        reasoning = [tok.decode(ids[1 : i + 1]) for i in range(1, begin - 1)]
        answer = [tok.decode(ids[begin : i + 1]) for i in range(begin, len(ids) - 1)]
        assert answer[-1] == row["text"]
        assert len(events) == 28 * (4 + row["decode_tokens"])
        assert (
            sum(n for _, n in events)
            == row["prefill"]["reads"] + row["decode"]["reads"]
        )
        print(
            json.dumps(
                dict(
                    run=rows[0],
                    result=row,
                    steps_s=[r["seconds"] for r in rows if "step" in r],
                    answer_prefixes=answer,
                    reasoning_prefixes=reasoning,
                    layer_reads_ms=[
                        [round((t - origin) * 1000, 2), n] for t, n in events
                    ],
                ),
                separators=(",", ":"),
            )
        )


run.output = collect
import run_fast

finish = run_fast.finish


def trace(job, z):
    result = finish(job, z)
    events.append((time.perf_counter(), 10))
    return result


run_fast.finish = trace
run.main()
