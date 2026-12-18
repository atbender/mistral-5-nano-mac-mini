# Mistral 5 Nano on a 16 GB M1 Mac mini

**95.2 billion parameters. 63.29 GB of source weights. 5.03 tokens/s on a 2020 Mac mini.**

The trick was to stop waiting for all ten experts. As soon as six finish loading, Metal starts computing while the other four are still on their way. Together with a custom kernel and an earlier start on the reads, that took the same 118-token response from **3.36 to 5.03 tok/s**. Every token ID matched.

[![Mistral 5 Nano generating its reasoning and answer at their recorded pace, with a live decode rate and token highlights](assets/replay.gif)](https://raw.githubusercontent.com/atbender/mistral-5-nano-mac-mini/main/assets/replay.mp4)

[Watch just the answer at 1×](https://raw.githubusercontent.com/atbender/mistral-5-nano-mac-mini/main/assets/answer.mp4) · [Full MP4](https://raw.githubusercontent.com/atbender/mistral-5-nano-mac-mini/main/assets/replay.mp4) · [Cover](assets/cover.png) · [Replay data](benchmarks/replay.json) · [First recording](benchmarks/first.json) · [Benchmark CSV](benchmarks/measurements.csv)

**Watch Mistral reason and answer at 1× speed.** After a 2× replay of prompt processing, the animation highlights each of the model’s 83 reasoning tokens in amber and its 32 answer tokens in green. Both streams come from decoding the recorded token IDs with the checkpoint tokenizer. The CLI still shows just the final answer.

The live rate uses the last five tokens in the current phase, or all available tokens until five arrive. Each phase ends with its own average. Reasoning took **16.58 s at 5.01 tok/s** and the answer took **6.27 s at 5.10 tok/s**. Both intervals include the first text token of that phase and exclude the control tokens.

The clock shows measured inference time. The full run generated 118 tokens including three control tokens. The **5.03 tok/s** overall decode figure uses all 117 steps after the first token. The prefill bar tracks 112 routed layer visits. The moving SSD-to-Metal diagram illustrates scheduling. The read counter uses measured expert record counts and includes reads served by the macOS file cache.

## Run it

We tested on macOS 26.5.2 with an M1, 8 CPU cores, 8 GPU cores, 16 GB of unified memory and a 1 TB internal SSD. You'll need Apple Silicon, Metal, Apple's command line tools, Git and [uv](https://docs.astral.sh/uv/). Allow about **140 GB free** for a local build. The download, packed files and converted model coexist during setup.

Read the [model terms](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/9cd610c3f4de49ebdaed5ca745acee74757713d6/LICENSE.md) before downloading. The [downloader](scripts/download.py) pins the checkpoint revision and verifies the [four source hashes](benchmarks/source-sha256.json).

```sh
git clone https://github.com/atbender/mistral-5-nano-mac-mini.git
cd mistral-5-nano-mac-mini
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.lock
.venv/bin/python scripts/download.py
.venv/bin/python pack.py checkpoint raw
.venv/bin/python verify.py checkpoint raw
.venv/bin/python convert.py --bits 4
clang -O3 -Wall -Wextra -dynamiclib fast/reader.c -o fast/reader.dylib
./ask-fast "Explain in two sentences why the sky is blue. Use simple language."
```

If you already have the [pinned release](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6), pass its directory in place of `checkpoint` and skip the download. We packed and verified the existing shards on a separate machine, then copied the 58.10 GB `raw/` directory to the mini. Conversion and inference ran locally on the mini. After conversion, the default runner uses `q4/`, the packed expert banks and tokenizer. No server or network connection is needed.

The CLI runs one greedy text sequence per process. The limit is **2,048 tokens** across prompt and output. The default output budget of 256 includes reasoning. Use `--tokens 512` for longer answers. The launchers stream the answer and timing to stderr. For machine-readable output, run the following.

```sh
.venv/bin/python fast/run_fast.py --threads 10 --chunk 8 --zero --overlap \
  --tokens 224 --prompt "Explain in two sentences why the sky is blue. Use simple language."
```

## What fits in memory?

Mistral's **NemoChonk Nano 95B A7B Preview** activates about 6.7B parameters per token. We quantize eligible shared matrices to 4-bit affine groups of 64 and keep that part of the model resident. Routers and norms keep their source precision. The default path preserves the original **MXFP4 routed experts** and selects all ten routes in each of 28 mixture-of-experts layers.

1. **Pack once.** [The packer](pack.py) puts both projections and their scale bytes together in a 3,342,336-byte record. Each layer has 512 records.
2. **Start the router early.** [The decoder](fast/run_fast.py) uses the pre-attention residual to select experts. Ten [native reader threads](fast/reader.c) issue parallel reads into aligned buffers while Metal runs attention and the shared branch.
3. **Compute in two groups.** [The Metal kernel](fast/packed.py) reads the packed records directly. It computes whichever six arrive first, then the other four. We restore the router's original order before the weighted sum so the reduction order stays the same.

Each generated step after the first requests about **936 MB** of expert data. The replay requested 125.74 GB including prompt processing. That's logical traffic. The SSD can do less physical work when records are cached. MLX peak allocation also excludes some host memory and filesystem cache.

## Measurements

| Prompt and run | Expert format | Generated | First token | Decode | All IDs match baseline |
| --- | --- | ---: | ---: | ---: | :---: |
| [Sky · baseline](benchmarks/sky_base.jsonl) | MXFP4 | 118 | 6.23 s | 3.36 tok/s | — |
| [Sky · fast](benchmarks/sky_fast.jsonl) | MXFP4 | 118 | 6.40 s | 5.02 tok/s | Yes |
| [Sky · fast repeat](benchmarks/sky_repeat.jsonl) | MXFP4 | 118 | 6.25 s | 5.04 tok/s | Yes |
| [Sky · first recording](benchmarks/first.json) | MXFP4 | 118 | 8.29 s | 4.98 tok/s | Yes |
| [Sky · animated replay](benchmarks/replay.json) | MXFP4 | 118 | 6.18 s | **5.03 tok/s** | Yes |
| [Sky · optional 3-bit](benchmarks/sky_three.jsonl) | Affine 3-bit | 122 | 5.40 s | 5.37 tok/s | No |
| [17 × 19 · baseline](benchmarks/math_base.jsonl) | MXFP4 | 26 | 6.19 s | 3.44 tok/s | — |
| [17 × 19 · fast](benchmarks/math_fast.jsonl) | MXFP4 | 26 | 6.05 s | 5.28 tok/s | Yes |
| [17 × 19 · optional 3-bit](benchmarks/math_three.jsonl) | Affine 3-bit | 23 | 5.11 s | 5.52 tok/s | No |

The baseline is [our earlier MLX runner](run.py) with six reader threads and the same 4-bit shared weights. Decode speed counts tokens after the first through EOS, including reasoning. In the replay, 117 timed steps took 23.28 s. The first token at 6.18 s starts reasoning. **Visible text began around 23.18 s** and the answer finished at 29.47 s, excluding startup. File caches stayed enabled between processes.

Both fast MXFP4 answers matched their baselines token for token. All three arithmetic runs returned 323. These two short prompts tell us little about general quality, long contexts or sampling.

### Optional 3-bit experts

Allow another **36.75 GiB** for a separate copy. This changes the weights and can change the answer. The original banks stay intact.

```sh
.venv/bin/python fast/convert3.py
./ask-fast --three "What is 17 times 19? Reply with just the number."
```

## Verify and replay

The [packing check](benchmarks/source-verification.log) compared 140 complete expert records and all 1,160 shared tensors with the source. The [Metal check](benchmarks/parity.log) compared both projections on 280 sampled experts across all 28 banks. All 215,040 output elements matched stock MLX. The [3-bit check](benchmarks/kernel3.log) showed small rounding differences against MLX with the same 3-bit weights.

```sh
# Check the committed traces and regenerate the benchmark table without the model
python3 scripts/check_replay.py
python3 fast/report.py

# Run on the configured mini
.venv/bin/python fast/verify_metal.py
.venv/bin/python scripts/record.py > my-replay.json

# Run the full comparison after building the optional 3-bit files
.venv/bin/python fast/check3.py
fast/measure.sh fast/new-trials
.venv/bin/python fast/report.py fast/new-trials
```

[The recorder](scripts/record.py) captures per-token timings and host-side layer read completions. [The renderer](scripts/render.py) uses the committed replay trace. To regenerate both square MP4s, the GIF and the cover, run `uv run --no-project --with pillow python scripts/render.py` on macOS with FFmpeg installed. For a new prompt, update the prompt-specific labels, token counts and layout in the renderer.

## Credits

- [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) released the model and tokenizer. [Apple MLX](https://github.com/ml-explore/mlx) provides the array framework and Metal backend.
- [Paul Witczak's MLX port](https://github.com/PaulWCZ/nemochonk_mlx/tree/c3795ab728637c761394828379b90684b9f57b26) provides the architecture, loader, kernels and converter. We adapted the converter to process vocabulary matrices in chunks. The vendored code retains its [MIT license](vendor/LICENSE).
- This follows our earlier [DeepSeek V4.1 Flash](https://github.com/atbender/deepseek-v41-flash-mac-mini) and [Inkling 2 Mini](https://github.com/atbender/inkling-2-mini-16gb-mac) experiments on a 16 GB Mac.

Original code and replay assets are licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution. Model weights are downloaded separately.
