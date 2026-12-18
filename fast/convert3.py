"""Convert the routed banks only, retaining the original MXFP4 files."""

import time
from pathlib import Path

import mlx.core as mx
import numpy as np

mx.set_cache_limit(256 << 20)
W = 1572864
S = 98304
R = 2 * (W + S)
G = 64
R3 = 2 * (768 * 4096 * 3 // 8 + 768 * 4096 // G * 4)
dest = Path("experts3")
dest.mkdir(exist_ok=True)
t = time.monotonic()
for k in range(28):
    name = f"expert-{k:02d}.bin"
    p = dest / name
    if p.exists():
        assert p.stat().st_size == 512 * R3
        continue
    tmp = p.with_suffix(".partial")
    with (Path("raw") / name).open("rb") as src, tmp.open("wb") as dst:
        for batch in range(32):
            d = np.fromfile(src, dtype="uint8", count=16 * R).reshape(16, R)
            pieces = []
            for a, out, inp in [(0, 4096, 768), (W + S, 768, 4096)]:
                w = mx.array(
                    d[:, a : a + W].copy().view("uint32").reshape(16, out, inp // 8)
                )
                s = mx.array(d[:, a + W : a + W + S].copy().reshape(16, out, inp // 32))
                srcx = mx.dequantize(
                    w, s, group_size=32, bits=4, mode="mxfp4", dtype=mx.bfloat16
                )
                q = mx.quantize(srcx, group_size=G, bits=3, mode="affine")
                pieces.extend(t.view(mx.uint8).reshape(16, -1) for t in q)
            result = mx.concatenate(pieces, axis=1)
            assert result.shape == (16, R3)
            np.asarray(result).tofile(dst)
    assert tmp.stat().st_size == 512 * R3
    tmp.rename(p)
    print(k + 1, round(time.monotonic() - t, 2), flush=True)
