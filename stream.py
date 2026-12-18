"""SSD-backed routed experts for NemoChonk. All 10 routes preserved, no expert requantization."""

from collections import OrderedDict
import ctypes, os, sys, time, fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
import mlx.core as mx
import mlx.nn as nn
from nemochonk_mlx import model as upstream
from nemochonk_mlx.loader import load_model
from nemochonk_mlx.kernels import clamped_relu2_metal

W = 768 * 4096 // 2
S = 768 * 4096 // 32
R = 2 * (W + S)
libc = ctypes.CDLL(None, use_errno=True)
pread = libc.pread
pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
pread.restype = ctypes.c_ssize_t


def read_record(fd, dest, pos):
    n = pread(fd, dest, R, pos)
    if n != R:
        raise OSError(f"pread returned {n} at {pos}, errno {ctypes.get_errno()}")


def aligned(n):
    a = np.empty(n + 16384, dtype=np.uint8)
    i = -a.ctypes.data % 16384
    return a[i : i + n]


class Reader:
    def __init__(self, threads=6, slots=0, direct=False, zero=False, slabs=False):
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None
        self.slots = slots
        self.direct = direct
        self.zero = zero
        self.slabs = slabs
        if slabs and slots < 10:
            raise ValueError("use at least 10 slots per layer for slabs")
        self.owner = None
        self.scratch = aligned(R * 10)
        self.reset_stats()

    def reset_stats(self):
        self.hits = self.reads = self.routes = 0
        self.io = self.sync = self.copy = 0.0

    def stats(self):
        return dict(
            hits=self.hits,
            reads=self.reads,
            routes=self.routes,
            read_MB=round(self.reads * R / 1e6, 2),
            io_s=round(self.io, 4),
            sync_s=round(self.sync, 4),
            copy_s=round(self.copy, 4),
        )

    def load(self, fd, cache, ids):
        n = len(ids)
        # A DLPack consumer may retain its memory until the Metal command finishes.
        # Never overwrite an outstanding view, even if a caller batches lazy work.
        if self.scratch.size < n * R or (self.owner and self.owner() is not None):
            self.scratch = aligned(R * n)
        now = time.perf_counter()
        buf = self.scratch[: n * R].reshape(n, R)
        ptr = buf.ctypes.data
        tasks = []
        missing = []
        for j, e in enumerate(ids):
            if e in cache:
                buf[j] = cache[e]
                cache.move_to_end(e)
                self.hits += 1
            else:
                missing.append((j, e))
                if self.pool:
                    tasks.append(self.pool.submit(read_record, fd, ptr + j * R, e * R))
                else:
                    read_record(fd, ptr + j * R, e * R)
        for t in tasks:
            t.result()
        self.reads += len(missing)
        if self.slots and not self.slabs:
            for j, e in missing[-self.slots :]:
                if len(cache) >= self.slots:
                    _, a = cache.popitem(last=False)
                    a[:] = buf[j]
                    cache[e] = a
                else:
                    cache[e] = buf[j].copy()
        self.io += time.perf_counter() - now
        now = time.perf_counter()
        # mx.array copies the staging buffer. The next read can safely reuse it.
        if self.zero:
            self.owner = weakref.ref(buf)
            arr = mx.from_dlpack(buf, copy=False)
        else:
            arr = mx.array(buf)
        self.copy += time.perf_counter() - now
        return arr


class StreamedExperts(nn.Module):
    def __init__(self, path, reader, scale=16.0):
        super().__init__()
        self.reader = reader
        self.scale = scale
        self.fd = os.open(path, os.O_RDONLY)
        if os.fstat(self.fd).st_size != 512 * R:
            raise ValueError(f"incomplete expert file {path}")
        if reader.direct:
            fcntl.fcntl(self.fd, 48, 1)  # macOS F_NOCACHE
        object.__setattr__(self, "_lru", OrderedDict())

    def __call__(self, x, indices):
        t = time.perf_counter()
        raw = indices.reshape(-1).tolist()
        self.reader.sync += time.perf_counter() - t
        self.reader.routes += len(raw)
        if min(raw) < 0 or max(raw) >= 512:
            raise ValueError("bad router index")
        if self.reader.slabs and len(raw) == 10:
            if not hasattr(self, "_slabs"):
                from slots import Slabs

                object.__setattr__(self, "_slabs", Slabs(self.reader.slots, aligned))
            return self._slabs.project(self.fd, self.reader, raw, x, self.scale, R)
        unique = list(dict.fromkeys(raw))
        if len(raw) >= 64:
            unique.sort()
        if len(unique) == len(raw) and len(raw) < 64:
            local = mx.arange(len(raw), dtype=mx.uint32).reshape(indices.shape)
        else:
            table = {v: i for i, v in enumerate(unique)}
            local = mx.array([table[v] for v in raw], dtype=mx.uint32).reshape(
                indices.shape
            )
        arr = self.reader.load(self.fd, self._lru, unique)

        def proj(z, start, out, inp, indices=local, sorted_indices=False):
            w = arr[:, start : start + W].view(mx.uint32).reshape(-1, out, inp // 8)
            scales = arr[:, start + W : start + W + S].reshape(-1, out, inp // 32)
            return mx.gather_qmm(
                z,
                w,
                scales,
                rhs_indices=indices,
                group_size=32,
                bits=4,
                mode="mxfp4",
                sorted_indices=sorted_indices,
            )

        if local.size >= 64:
            flat = local.reshape(-1)
            order = mx.argsort(flat)
            inverse = mx.argsort(order)
            ix = flat[order]
            values = x.reshape(-1, 1, x.shape[-1])[order // local.shape[-1]]
            h = proj(values, 0, 4096, 768, ix, True)
            y = proj(clamped_relu2_metal(h, self.scale), W + S, 768, 4096, ix, True)
            return y[inverse].reshape(*indices.shape, x.shape[-1])
        h = proj(mx.expand_dims(x, (-2, -3)), 0, 4096, 768)
        return proj(clamped_relu2_metal(h, self.scale), W + S, 768, 4096).squeeze(-2)


class RowEmbedding(nn.Module):
    def __init__(self, path):
        super().__init__()
        assert path.stat().st_size == 262144 * 3072 * 2
        self.fd = os.open(path, os.O_RDONLY)

    def __call__(self, ids):
        rows = [os.pread(self.fd, 6144, i * 6144) for i in ids.reshape(-1).tolist()]
        data = np.frombuffer(b"".join(rows), np.uint16).reshape(*ids.shape, 3072)
        return mx.array(data).view(mx.bfloat16)


def load(folder, reader, raw="raw"):
    # Replace the expert constructor BEFORE model init. No giant lazy tensors or dummy weights.
    original = upstream.SwitchClampedReLU2MLP
    paths = iter(Path(raw) / f"expert-{i:02}.bin" for i in range(28))

    def create(input_dims, hidden_dims, num_experts, clamp_scale):
        assert (input_dims, hidden_dims, num_experts) == (768, 4096, 512)
        return StreamedExperts(next(paths), reader, clamp_scale)

    embed_path = Path(folder) / "embeddings.bf16"
    init = upstream.MistralLarge5Model.__init__
    if embed_path.exists():

        def row_init(self, args):
            init(self, args)
            self.embed_tokens = RowEmbedding(embed_path)

        upstream.MistralLarge5Model.__init__ = row_init
    upstream.SwitchClampedReLU2MLP = create
    try:
        model, args = load_model(folder)
    finally:
        upstream.SwitchClampedReLU2MLP = original
    assert next(paths, None) is None
    model.eval()
    return model
