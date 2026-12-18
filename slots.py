"""Read W1, S1, W2, S2 in one preadv directly into contiguous projection arrays."""

import os, weakref, time
from collections import OrderedDict
import numpy as np
import mlx.core as mx
from nemochonk_mlx.kernels import clamped_relu2_metal


def readv(fd, views, offset, n):
    count = os.preadv(fd, views, offset)
    if count != n:
        raise OSError(f"preadv {count} != {n}")


class Slabs:
    def __init__(self, n, aligned):
        self.n = n
        self.views = []
        for out, inp in [(4096, 768), (768, 4096)]:
            w = aligned(n * out * inp // 2).view(np.uint32).reshape(n, out, inp // 8)
            s = aligned(n * out * inp // 32).reshape(n, out, inp // 32)
            self.views.extend([w, s])
        self.slot = OrderedDict()
        self.refs = []

    def project(self, fd, r, raw, x, scale, record_size):
        # A slot may only be reused once every outstanding GPU read finishes.
        if any(ref() is not None for ref in self.refs):
            mx.synchronize()
            if any(ref() is not None for ref in self.refs):
                raise RuntimeError(
                    "outstanding DLPack readers, evaluate the previous token first"
                )
        start = time.perf_counter()
        missing = []
        for e in raw:
            if e in self.slot:
                self.slot.move_to_end(e)
                r.hits += 1
            else:
                missing.append(e)
        tasks = []
        for e in missing:
            j = (
                len(self.slot)
                if len(self.slot) < self.n
                else self.slot.popitem(last=False)[1]
            )
            self.slot[e] = j
            args = (fd, [v[j] for v in self.views], e * record_size, record_size)
            if r.pool:
                tasks.append(r.pool.submit(readv, *args))
            else:
                readv(*args)
        for f in tasks:
            f.result()
        r.reads += len(missing)
        r.io += time.perf_counter() - start
        start = time.perf_counter()
        views = [v.view() for v in self.views]
        self.refs = [weakref.ref(v) for v in views]
        w1, s1, w2, s2 = [mx.from_dlpack(v, copy=False) for v in views]
        r.copy += time.perf_counter() - start
        ids = mx.array([self.slot[e] for e in raw], dtype=mx.uint32).reshape(1, 1, -1)

        def project(a, w, s):
            return mx.gather_qmm(
                a, w, s, rhs_indices=ids, group_size=32, bits=4, mode="mxfp4"
            )

        a = project(mx.expand_dims(x, (-2, -3)), w1, s1)
        return project(clamped_relu2_metal(a, scale), w2, s2).squeeze(-2)
