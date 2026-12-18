import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "vendor"))
import qthree as q

from stream import mx, np

mx.random.seed(123)
for i in (0, 13, 27):
    a = mx.array(
        np.fromfile(
            f"experts3/expert-{i:02d}.bin", count=q.R3 * 10, dtype="uint8"
        ).reshape(10, -1)
    )
    x = mx.random.normal((1, 1, 768)).astype(mx.bfloat16)
    ids = mx.arange(10, dtype=mx.uint32)
    ref = q.apply(a, x, ids.reshape(1, 1, 10))
    y = q.expert(a, x, ids)
    mx.eval(ref, y)
    print(
        i,
        mx.max(mx.abs(ref - y)).item(),
        mx.sum(ref != y).item(),
        mx.max(mx.abs(ref)).item(),
    )
    for f in (
        lambda a=a, x=x, ids=ids: q.expert(a, x, ids),
        lambda a=a, x=x, ids=ids: q.apply(a, x, ids.reshape(1, 1, 10)),
    ):
        t = time.perf_counter()
        for j in range(20):
            mx.eval(f())
        print(round((time.perf_counter() - t) * 50, 3))
