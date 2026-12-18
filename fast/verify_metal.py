"""Compare both expert projections against stock MLX using original packed bytes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "vendor"))
from nemochonk_mlx.kernels import clamped_relu2_metal
from packed import expert

from stream import R, S, W, mx, np

mx.random.seed(15)
errs = []
for layer in range(28):
    idx = np.random.default_rng(layer).choice(512, 10, replace=False)
    with open(f"raw/expert-{layer:02d}.bin", "rb") as f:
        data = []
        for e in idx:
            f.seek(int(e) * R)
            data.append(np.frombuffer(f.read(R), np.uint8))
    a = mx.array(np.stack(data))
    x = mx.random.normal((1, 1, 768)).astype(mx.bfloat16)
    slots = mx.array([6, 9, 2, 1, 0, 3, 7, 8, 5, 4], mx.uint32)

    def stock(z, off, n, k, a=a, slots=slots):
        w = a[:, off : off + W].view(mx.uint32).reshape(10, n, k // 8)
        s = a[:, off + W : off + W + S].reshape(10, n, k // 32)
        return mx.gather_qmm(
            z,
            w,
            s,
            rhs_indices=slots.reshape(1, 1, 10),
            group_size=32,
            bits=4,
            mode="mxfp4",
        )

    h = stock(mx.expand_dims(x, (-2, -3)), 0, 4096, 768)
    y = stock(clamped_relu2_metal(h, 16.0), W + S, 768, 4096).squeeze(-2)
    z = mx.concatenate([expert(a, x, slots[:6]), expert(a, x, slots[6:])], axis=2)
    errs.append(
        (mx.sum(y != z).item(), mx.max(mx.abs(y - z)).item(), mx.max(mx.abs(y)).item())
    )
print(
    "28 banks, 280 random experts",
    sum(r[0] for r in errs),
    "unequal of",
    28 * 10 * 768,
    "max error",
    max(r[1] for r in errs),
    "peak signal",
    max(r[2] for r in errs),
)
