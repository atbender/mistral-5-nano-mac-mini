"""Single-sequence MLX decoder. Compute whichever expert records arrive first."""

import ctypes as ct
import os
import sys
import time
import weakref
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run
import stream
from stream import aligned, mx, upstream

# Decoder-specific options precede run.py arguments.
three = sys.argv[1:2] == ["--three"]
if three:
    del sys.argv[1]
    import qthree

    qthree.setup()
    stream.StreamedExperts.__call__ = qthree.prefill
    expert = qthree.expert
else:
    from packed import expert
R = stream.R
old = upstream.MistralLarge5DecoderLayer.__call__

lib = ct.CDLL(str(Path(__file__).resolve().with_name("reader.dylib")))
ptr = ct.c_void_p
lib.create_pool.argtypes = [ct.c_size_t]
lib.create_pool.restype = ptr
lib.finish.argtypes = [ptr]
lib.finish.restype = None
lib.first.argtypes = [ptr, ptr]
lib.queue_reads.argtypes = [ptr, ct.c_int, ptr, ptr, ct.c_int]
lib.rest.argtypes = [ptr, ptr]


class Native:
    def __init__(self, n):
        self.n = n
        self.pool = lib.create_pool(R)
        if not self.pool:
            raise RuntimeError("reader pool")
        self.cleanup = weakref.finalize(self, lib.finish, self.pool)
        self.order = (ct.c_uint32 * 10)()
        self.buf = aligned(R * 10).reshape(10, R)
        self.ref = None


def start(m, indices):
    r = m.experts.reader
    t = time.perf_counter()
    raw = indices.reshape(-1).tolist()
    if len(raw) != 10 or m.experts.scale != 16.0:
        raise ValueError("Expected 10 routes and a clamp of 16")
    r.sync += time.perf_counter() - t
    r.routes += 10
    t = time.perf_counter()
    if not hasattr(r, "native"):
        r.native = Native(6)
    b = r.native
    if b.ref and b.ref() is not None:
        b.buf = aligned(R * 10).reshape(10, R)
    # MLX owns the view until the previous GPU read is complete.
    view = b.buf.view()
    b.ref = weakref.ref(view)
    arr = mx.from_dlpack(view, copy=False)
    ids = (ct.c_uint32 * 10)(*raw)
    err = lib.queue_reads(b.pool, m.experts.fd, b.buf.ctypes.data, ids, b.n)
    if err:
        raise OSError(err, os.strerror(err))
    return t, r, b, arr


def finish(job, z):
    t, r, b, arr = job
    err = lib.first(b.pool, b.order)
    if err:
        raise OSError(err, os.strerror(err))
    h = expert(arr, z, mx.array(b.order[: b.n], mx.uint32))
    mx.async_eval(h)
    err = lib.rest(b.pool, b.order)
    if err:
        raise OSError(err, os.strerror(err))
    r.reads += 10
    r.io += time.perf_counter() - t
    order = b.order[:]
    c = expert(arr, z, mx.array(order[b.n :], mx.uint32))
    # Restore router order so summation has the same rounding as in run.py.
    return mx.take(
        mx.concatenate([h, c], axis=2),
        mx.array([order.index(i) for i in range(10)], mx.uint32),
        axis=2,
    )


def early(
    self, streams, mask=None, cache=None, indexer_cache=None, verify_snapshots=None
):
    m = self.mlp
    if streams.shape[1] != 1 or not isinstance(m, upstream.MistralLatentMoE):
        return old(self, streams, mask, cache, indexer_cache, verify_snapshots)
    shortcut = m.shortcut_wide_residual.read_normed(streams, m.shortcut_norm)
    indices, weights = m._route(shortcut)
    mx.async_eval(indices, weights)
    job = None
    try:
        z = m.routed_expert_down_proj(shortcut)
        v = self.attention_wide_residual.read_normed(streams, self.input_layernorm)
        if self.spec.is_linear_attention:
            a = self.self_attn(
                v, mask=mask, cache=cache, verify_snapshots=verify_snapshots
            )
        else:
            a = self.self_attn(v, mask=mask, cache=cache, indexer_cache=indexer_cache)
        # Attention is lazy here. Queue the disk reads before submitting it to Metal.
        job = start(m, indices)
        streams = self.attention_wide_residual.write(streams, a)
        inp = self.ffn_wide_residual.read_normed(streams, self.post_attention_layernorm)
        shared = m.shared_experts(inp)
        mx.async_eval(z, shared)
        vals = finish(job, z)
    except BaseException:
        if job:
            lib.rest(job[2].pool, job[2].order)
        raise
    routed = mx.sum(vals * weights[..., None], axis=-2)
    y = m.routed_expert_up_proj(m.routed_expert_norm(routed)) + shared
    mx.async_eval(y)
    streams = self.ffn_wide_residual.write(streams, y)
    return streams


upstream.MistralLarge5DecoderLayer.__call__ = early
emit = run.output


def output(**row):
    if "options" in row:
        row["expert_format"] = "affine3" if three else "mxfp4"
        row["runner"] = "fast"
    emit(**row)


run.output = output
if __name__ == "__main__":
    run.main()
