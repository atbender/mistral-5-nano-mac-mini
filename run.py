"""Greedy one-sequence text generation. TTFT excludes initialization. Decode excludes first token."""

import argparse, json, time, resource, subprocess, statistics, sys
from pathlib import Path
from stream import Reader, load, mx
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

clock = time.perf_counter


def output(**kw):
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def memory():
    return dict(
        mlx_peak_MB=round(mx.get_peak_memory() / 1e6),
        metal_MB=round(mx.get_active_memory() / 1e6),
        maxrss_MB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6),
        swap=subprocess.check_output(
            ["sysctl", "-n", "vm.swapusage"], text=True
        ).strip(),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="q4")
    p.add_argument(
        "--prompt", default="What is the capital of France? Reply with one word."
    )
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--chunk", type=int, default=4, choices=range(1, 17))
    p.add_argument("--threads", type=int, default=6, choices=range(1, 17))
    p.add_argument("--slots", type=int, default=0, choices=range(0, 41))
    p.add_argument("--direct", action="store_true")
    p.add_argument("--zero", action="store_true")
    p.add_argument("--overlap", action="store_true")
    p.add_argument("--slabs", action="store_true")
    p.add_argument(
        "--plain",
        action="store_true",
        help="Use raw text completion with BOS, without chat framing",
    )
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--raw", default="raw")
    p.add_argument(
        "--live", action="store_true", help="Print answer to stderr as it arrives"
    )
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    if a.tokens < 1:
        p.error("tokens must be positive")
    t0 = clock()
    mx.set_cache_limit(192 << 20)
    mx.set_memory_limit(10 << 30)
    reader = Reader(a.threads, a.slots, a.direct, a.zero, a.slabs)
    tok = MistralTokenizer.from_file(str(Path(a.raw) / "tekken.json"))
    base = tok.instruct_tokenizer.tokenizer
    if a.plain:
        ids = base.encode(a.prompt, bos=True, eos=False)
    else:
        req = ChatCompletionRequest(
            messages=[UserMessage(content=a.prompt)], reasoning_effort="low"
        )
        ids = tok.encode_chat_completion(req).tokens
    if len(ids) + a.tokens > 2048:
        p.error(
            "this experiment covers short prompts and outputs up to 2048 tokens total"
        )
    if a.overlap:
        import overlap

        overlap.enable()
    model = load(a.model, reader, a.raw)
    mx.clear_cache()
    output(
        options=vars(a),
        device=mx.device_info()["device_name"],
        load_s=round(clock() - t0, 3),
        prompt_tokens=len(ids),
        **memory(),
    )
    for trial in range(a.repeat):
        cache = model.make_cache()
        index = model.make_indexer_caches()

        def step(tokens):
            h = model.model(
                mx.array([tokens], mx.uint32), cache=cache, indexer_caches=index
            )
            logits = model.project_logits(h[:, -1:, :])
            pick = mx.argmax(logits, axis=-1)
            if not mx.isfinite(mx.max(logits)).item():
                raise ArithmeticError("non-finite logits")
            return pick.item()

        reader.reset_stats()
        start = clock()
        for pos in range(0, len(ids), a.chunk):
            block = ids[pos : pos + a.chunk]
            if pos + len(block) < len(ids):
                h = model.model(
                    mx.array([block], mx.uint32), cache=cache, indexer_caches=index
                )
                mx.eval(h)
            else:
                first = step(block)
        stamp = clock()
        ttft = stamp - start
        out = [first]
        timer = []
        io_prefill = reader.stats()
        if a.live and first == 34:
            print(f"First token in {ttft:.2f}s. Generating the answer…", file=sys.stderr)
        shown = ""

        def render():
            nonlocal shown
            start = 0
            if 34 in out:
                if 35 not in out:
                    return ""
                start = out.index(35) + 1
            text = base.decode(out[start:])
            if a.live and text.startswith(shown) and not text.endswith("\ufffd"):
                print(text[len(shown) :], end="", file=sys.stderr, flush=True)
                shown = text
            return text

        render()
        if not a.quiet:
            output(first_token=first, ttft_s=round(ttft, 4), **io_prefill)
        reader.reset_stats()
        for i in range(a.tokens - 1):
            if out[-1] == base.eos_id:
                break
            t = clock()
            out.append(step([out[-1]]))
            timer.append(clock() - t)
            render()
            if not a.quiet:
                output(step=i + 1, id=out[-1], seconds=round(timer[-1], 4))
        answer = render()
        if a.live:
            speed = f"{len(timer) / sum(timer):.2f} tok/s" if timer else "one token"
            print(
                f"\n{ttft:.2f}s to first token · {speed} · {len(out)} generated",
                file=sys.stderr,
            )
            if out[-1] != base.eos_id:
                print("Token limit reached.", file=sys.stderr)
        output(
            trial=trial,
            ids=out,
            text=answer,
            finished=out[-1] == base.eos_id,
            prefill=io_prefill,
            decode=reader.stats(),
            ttft_s=round(ttft, 4),
            decode_tokens=len(timer),
            seconds=round(sum(timer), 4),
            tok_s=round(len(timer) / sum(timer), 4) if timer else None,
            median_s=round(statistics.median(timer), 4) if timer else None,
            **memory(),
        )
        del cache, index


if __name__ == "__main__":
    main()
