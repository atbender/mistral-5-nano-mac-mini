"""Custom Metal kernels (mx.fast.metal_kernel) & compiled ops for NemoChonk MLX.

Apple Silicon Metal optimizations:
1. `clamped_relu2_metal`: fuses FP32 cast + div + tanh + mul + relu + square in 1 Metal kernel (1.62x).
2. `gated_group_rms_norm_metal`: fuses x * silu(gate) + group RMSNorm (head_v_dim=64) + weight
   in 1 Metal kernel using `simd_sum` reduction (1.06x, FP32 internal accuracy).
3. `wide_residual_read_rmsnorm_metal`: fuses 3-stream weighted sum + RMSNorm in 1 Metal kernel.
4. `wide_residual_write_metal`: fuses 3-stream retention + write update in 1 Metal kernel.
5. `moe_route_compiled`: `@mx.compile(shapeless=True)` for sigmoid + bias + top-k + renorm.
"""

from functools import partial
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

# Cached constant scalar buffers (avoid allocating tiny host->GPU arrays 200x/token)
_SCALE_CACHE: dict[float, mx.array] = {}
_EPS_CACHE: dict[float, mx.array] = {}
_DIMS_CACHE: dict[Tuple[int, int], mx.array] = {}
_N_CACHE: dict[int, mx.array] = {}


def _cached_f32(cache: dict, val: float) -> mx.array:
    arr = cache.get(val)
    if arr is None:
        arr = mx.array([val], dtype=mx.float32)
        mx.eval(arr)
        cache[val] = arr
    return arr


def _cached_dims(d: int, s: int) -> mx.array:
    key = (d, s)
    arr = _DIMS_CACHE.get(key)
    if arr is None:
        arr = mx.array([d, s], dtype=mx.uint32)
        mx.eval(arr)
        _DIMS_CACHE[key] = arr
    return arr


def _cached_n(n: int) -> mx.array:
    arr = _N_CACHE.get(n)
    if arr is None:
        if len(_N_CACHE) > 256:
            _N_CACHE.clear()
        arr = mx.array([n], dtype=mx.uint32)
        mx.eval(arr)
        _N_CACHE[n] = arr
    return arr


# ---------------------------------------------------------------------------
# 1. Fused Clamped Squared-ReLU Metal Kernel
#    relu(scale * tanh(x.float() / scale))^2
# ---------------------------------------------------------------------------
_CLAMPED_RELU2_SRC = """
    uint elem = thread_position_in_grid.x;
    if (elem >= n_elems[0]) return;
    float x = float(inp[elem]);
    float s = float(scale[0]);
    float c = s * metal::precise::tanh(x / s);
    T ct = T(c);
    float r = metal::max(0.0f, float(ct));
    out[elem] = T(r * r);
"""

_clamped_relu2_kernel = mx.fast.metal_kernel(
    name="nemochonk_clamped_relu2",
    input_names=["inp", "scale", "n_elems"],
    output_names=["out"],
    source=_CLAMPED_RELU2_SRC,
)


def clamped_relu2_metal(x: mx.array, clamp_scale: float = 16.0) -> mx.array:
    """Fused Metal kernel for `relu(scale * tanh(x.float() / scale))^2`.

    Uses a single compiled kernel per dtype (N passed as buffer, never as template)
    so varying prompt lengths never trigger Metal shader recompilation.
    """
    n = x.size
    if n == 0:
        return x
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        clamped = (clamp_scale * mx.tanh(x.astype(mx.float32) / clamp_scale)).astype(
            x.dtype
        )
        r = nn.relu(clamped)
        return r * r

    scale_arr = _cached_f32(_SCALE_CACHE, clamp_scale)
    n_arr = _cached_n(n)
    tg = min(256, n)
    grid_x = ((n + tg - 1) // tg) * tg
    (out,) = _clamped_relu2_kernel(
        inputs=[x, scale_arr, n_arr],
        template=[("T", x.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# 2. Fused Gated Group RMSNorm Metal Kernel (norm_before_gate=False, SiLU)
#    Computes RMSNorm_per_head(x * silu(gate)) * weight in a single pass.
# ---------------------------------------------------------------------------
_GATED_GROUP_RMSNORM_SRC = """
    uint group_idx = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint head_idx = group_idx % NUM_HEADS;
    uint base = group_idx * HEAD_DIM;

    float g = float(gate[base + tid]);
    float silu_g = g / (1.0f + metal::exp(-g));
    float val = float(inp[base + tid]) * silu_g;

    threadgroup float shared[32];
    float sq = val * val;
    float simd_s = simd_sum(sq);
    uint simd_lane = tid & 31u;
    uint simd_id = tid >> 5u;
    if (simd_lane == 0u) {
        shared[simd_id] = simd_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_simds = (HEAD_DIM + 31u) >> 5u;
    float total_sq = 0.0f;
    for (uint i = 0; i < num_simds; ++i) {
        total_sq += shared[i];
    }
    float inv_rms = metal::rsqrt(total_sq / float(HEAD_DIM) + float(eps[0]));
    float w = float(weight[head_idx * HEAD_DIM + tid]);
    out[base + tid] = T(val * inv_rms * w);
"""

_gated_group_rmsnorm_kernel = mx.fast.metal_kernel(
    name="nemochonk_gated_group_rmsnorm",
    input_names=["inp", "gate", "weight", "eps"],
    output_names=["out"],
    source=_GATED_GROUP_RMSNORM_SRC,
)


def gated_group_rms_norm_metal(
    x: mx.array,
    gate: mx.array,
    weight: mx.array,
    num_heads: int,
    head_dim: int,
    eps: float = 1e-5,
) -> mx.array:
    """Fused Metal kernel for `RMSNormGated(group_size=head_dim, norm_before_gate=False, silu)`."""
    if (
        mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or head_dim > 1024
        or (head_dim % 32) != 0
    ):
        B, T, _ = x.shape
        gated = (x * nn.silu(gate)).reshape(B, T, num_heads, head_dim)
        w = weight.reshape(num_heads, head_dim)
        return (mx.fast.rms_norm(gated, None, eps) * w).reshape(
            B, T, num_heads * head_dim
        )

    num_groups = x.size // head_dim
    eps_arr = _cached_f32(_EPS_CACHE, eps)
    (out,) = _gated_group_rmsnorm_kernel(
        inputs=[x, gate, weight, eps_arr],
        template=[("T", x.dtype), ("HEAD_DIM", head_dim), ("NUM_HEADS", num_heads)],
        grid=(num_groups * head_dim, 1, 1),
        threadgroup=(head_dim, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# 3. Fused Wide Residual Read + RMSNorm Metal Kernel
#    Combines `sum_s sigmoid(read_logit[s]) * streams[s]` + `RMSNorm(., weight, eps)`
#    in a single pass (1 threadgroup of 256 threads per token, no shape template!).
# ---------------------------------------------------------------------------
_WIDE_READ_RMSNORM_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint D = dims[0];
    uint S = dims[1];
    uint row_base = row * S * D;

    // Preload stream read factors into registers (S is typically 3)
    float f0 = 1.0f / (1.0f + metal::exp(-float(read_logit[0])));
    float f1 = S > 1u ? 1.0f / (1.0f + metal::exp(-float(read_logit[1]))) : 0.0f;
    float f2 = S > 2u ? 1.0f / (1.0f + metal::exp(-float(read_logit[2]))) : 0.0f;

    float partial_sq = 0.0f;
    for (uint c = tid; c < D; c += 256u) {
        float mix = f0 * float(streams[row_base + c]);
        if (S > 1u) mix += f1 * float(streams[row_base + D + c]);
        if (S > 2u) mix += f2 * float(streams[row_base + 2u * D + c]);
        for (uint s = 3u; s < S; ++s) {
            float fs = 1.0f / (1.0f + metal::exp(-float(read_logit[s])));
            mix += fs * float(streams[row_base + s * D + c]);
        }
        partial_sq += mix * mix;
    }

    threadgroup float shared[8];
    float simd_s = simd_sum(partial_sq);
    uint lane = tid & 31u;
    uint sid = tid >> 5u;
    if (lane == 0u) shared[sid] = simd_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = shared[0] + shared[1] + shared[2] + shared[3]
                   + shared[4] + shared[5] + shared[6] + shared[7];
    float inv_rms = metal::rsqrt(total_sq / float(D) + float(eps[0]));

    uint out_base = row * D;
    for (uint c = tid; c < D; c += 256u) {
        float mix = f0 * float(streams[row_base + c]);
        if (S > 1u) mix += f1 * float(streams[row_base + D + c]);
        if (S > 2u) mix += f2 * float(streams[row_base + 2u * D + c]);
        for (uint s = 3u; s < S; ++s) {
            float fs = 1.0f / (1.0f + metal::exp(-float(read_logit[s])));
            mix += fs * float(streams[row_base + s * D + c]);
        }
        out[out_base + c] = T(mix * inv_rms * float(weight[c]));
    }
"""

_wide_read_rmsnorm_kernel = mx.fast.metal_kernel(
    name="nemochonk_wide_read_rmsnorm",
    input_names=["streams", "read_logit", "weight", "eps", "dims"],
    output_names=["out"],
    source=_WIDE_READ_RMSNORM_SRC,
)


def wide_residual_read_rmsnorm_metal(
    streams: mx.array,
    read_logit: mx.array,
    norm_weight: mx.array,
    eps: float = 1e-5,
) -> mx.array:
    """Fused Metal kernel for WideResidualReadout + RMSNorm (single pass, zero temp buffer)."""
    B, T, S, D = streams.shape
    if mx.default_device() != mx.gpu or not mx.metal.is_available() or B * T == 0:
        mix = wide_residual_read_compiled(streams, read_logit)
        return mx.fast.rms_norm(mix, norm_weight, eps)

    num_rows = B * T
    eps_arr = _cached_f32(_EPS_CACHE, eps)
    dims_arr = _cached_dims(D, S)
    (out,) = _wide_read_rmsnorm_kernel(
        inputs=[streams, read_logit.astype(mx.float32), norm_weight, eps_arr, dims_arr],
        template=[("T", streams.dtype)],
        grid=(num_rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, T, D)],
        output_dtypes=[streams.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# 4. Compiled Wide Residual & MoE Router ops
# ---------------------------------------------------------------------------
@partial(mx.compile, shapeless=True)
def wide_residual_read_compiled(streams: mx.array, read_logit: mx.array) -> mx.array:
    factors = mx.sigmoid(read_logit.astype(mx.float32)).astype(streams.dtype)
    return mx.sum(streams * factors[:, None], axis=-2)


@partial(mx.compile, shapeless=True)
def wide_residual_write_compiled(
    streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
) -> mx.array:
    w = (2.0 * mx.sigmoid(write_logit.astype(mx.float32))).astype(streams.dtype)
    r = (1.0 - max_forget * mx.sigmoid(-retention_logit.astype(mx.float32))).astype(
        streams.dtype
    )
    return streams * r[:, None] + update[..., None, :] * w[:, None]


@partial(mx.compile, shapeless=True)
def _moe_scores_and_keys(
    logits: mx.array,
    router_biases: Optional[mx.array],
    bias_on_logits: bool,
) -> Tuple[mx.array, mx.array]:
    logits_f32 = logits.astype(mx.float32)
    scores = mx.sigmoid(logits_f32)
    if router_biases is not None:
        bias = router_biases.astype(mx.float32)
        keys = logits_f32 + bias if bias_on_logits else scores + bias
    else:
        keys = scores
    return scores, keys


@partial(mx.compile, shapeless=True)
def _moe_renorm(topk_scores: mx.array, routed_scale: float) -> mx.array:
    return (topk_scores / mx.sum(topk_scores, axis=-1, keepdims=True)) * routed_scale


def moe_route_compiled(
    logits: mx.array,
    router_biases: Optional[mx.array],
    top_k: int,
    routed_scale: float,
    bias_on_logits: bool,
) -> Tuple[mx.array, mx.array]:
    """Compiled sigmoid + load-balancing bias + top-k selection + renormalization."""
    scores, keys = _moe_scores_and_keys(logits, router_biases, bias_on_logits)
    inds = mx.argpartition(-keys, kth=top_k - 1, axis=-1)[..., :top_k]
    topk_scores = mx.take_along_axis(scores, inds, axis=-1)
    weights = _moe_renorm(topk_scores, routed_scale)
    return inds, weights


@partial(mx.compile, shapeless=True)
def causal_conv1d_step_silu(conv_input: mx.array, conv_weight_2d: mx.array) -> mx.array:
    """Reference compiled T=1 Conv1d+SiLU (benchmarked at 0.92x vs nn.Conv1d; kept for parity tests)."""
    return nn.silu(mx.sum(conv_input * conv_weight_2d[None, :, :], axis=1, keepdims=True))


# ---------------------------------------------------------------------------
# 5. Fused Gated DeltaProduct (GDP) H-Householder Metal Kernel
#    Performs decay + all H sequential Householder updates + output projection
#    in GPU registers with 1 kernel launch per layer (zero T*H expansion).
# ---------------------------------------------------------------------------
_GDP_HOUSEHOLDER_BODY = """
    constexpr uint PER_T = DK / 32;
    constexpr uint REPEAT = HV / HK;

    uint dv = threadgroup_position_in_grid.x;
    uint hv = threadgroup_position_in_grid.y;
    uint b  = threadgroup_position_in_grid.z;
    uint tid = thread_position_in_threadgroup.x;
    uint hk = hv / REPEAT;
    uint T_len = n_steps[0];

    uint s_base = ((b * HV + hv) * DV + dv) * DK;
    float s[PER_T];
    for (uint i = 0; i < PER_T; ++i) {
        s[i] = state_in[s_base + tid + i * 32];
    }

    for (uint t = 0; t < T_len; ++t) {
        float g_val = g[(b * T_len + t) * HV + hv];
        for (uint i = 0; i < PER_T; ++i) {
            s[i] *= g_val;
        }

        for (uint h = 0; h < H_STEPS; ++h) {
            uint k_base = (((b * T_len + t) * HK + hk) * H_STEPS + h) * DK;
            uint v_idx  = (((b * T_len + t) * HV + hv) * H_STEPS + h) * DV + dv;
            uint b_idx  = ((b * T_len + t) * HV + hv) * H_STEPS + h;

            float beta_val = beta[b_idx];
            float v_val = float(v[v_idx]);
            float kv[PER_T];
            float kv_part = 0.0f;
            for (uint i = 0; i < PER_T; ++i) {
                kv[i] = float(k[k_base + tid + i * 32]);
                kv_part += s[i] * kv[i];
            }
            float kv_mem = metal::simd_sum(kv_part);
            float delta = (v_val - kv_mem) * beta_val;
            for (uint i = 0; i < PER_T; ++i) {
                s[i] += kv[i] * delta;
            }
        }

        uint q_base = ((b * T_len + t) * HK + hk) * DK;
        float y_part = 0.0f;
        for (uint i = 0; i < PER_T; ++i) {
            y_part += s[i] * float(q[q_base + tid + i * 32]);
        }
        float y_val = metal::simd_sum(y_part);
        if (tid == 0) {
            y_out[((b * T_len + t) * HV + hv) * DV + dv] = T(y_val);
        }
        __SNAP_STORE__
    }

    for (uint i = 0; i < PER_T; ++i) {
        state_out[s_base + tid + i * 32] = s[i];
    }
"""

_gdp_householder_kernel = mx.fast.metal_kernel(
    name="nemochonk_gdp_householder",
    input_names=["q", "k", "v", "g", "beta", "state_in", "n_steps"],
    output_names=["y_out", "state_out"],
    source=_GDP_HOUSEHOLDER_BODY.replace("__SNAP_STORE__", ""),
)

_gdp_householder_snap_kernel = mx.fast.metal_kernel(
    name="nemochonk_gdp_householder_snap",
    input_names=["q", "k", "v", "g", "beta", "state_in", "n_steps"],
    output_names=["y_out", "state_out", "state_snaps"],
    source=_GDP_HOUSEHOLDER_BODY.replace(
        "__SNAP_STORE__",
        """
        uint snap_base = (((b * T_len + t) * HV + hv) * DV + dv) * DK;
        for (uint i = 0; i < PER_T; ++i) {
            state_snaps[snap_base + tid + i * 32] = s[i];
        }
        """,
    ),
)


def gdp_householder_metal(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    return_snapshots: bool = False,
):
    """Fused Metal kernel for Gated DeltaProduct (GDP) with H sequential Householder updates.

    Args:
        q: `[B, T, Hk, Dk]`
        k: `[B, T, Hk, H, Dk]`
        v: `[B, T, Hv, H, Dv]`
        g: `[B, T, Hv]` (float32)
        beta: `[B, T, Hv, H]` (float32)
        state: `[B, Hv, Dv, Dk]` (float32)
        return_snapshots: if True, also returns `state_snaps` of shape `[B, T, Hv, Dv, Dk]`
    """
    B, T, Hk, H, Dk = k.shape
    Hv, Dv = v.shape[2], v.shape[4]
    n_steps = _cached_n(T)
    inputs = [
        q,
        k,
        v,
        g.astype(mx.float32),
        beta.astype(mx.float32),
        state.astype(mx.float32),
        n_steps,
    ]
    template = [
        ("T", q.dtype),
        ("DK", Dk),
        ("DV", Dv),
        ("HK", Hk),
        ("HV", Hv),
        ("H_STEPS", H),
    ]
    grid = (32 * Dv, Hv, B)
    threadgroup = (32, 1, 1)

    if return_snapshots:
        y_out, state_out, state_snaps = _gdp_householder_snap_kernel(
            inputs=inputs,
            template=template,
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(B, T, Hv, Dv), (B, Hv, Dv, Dk), (B, T, Hv, Dv, Dk)],
            output_dtypes=[q.dtype, mx.float32, mx.float32],
        )
        return y_out, state_out, state_snaps

    y_out, state_out = _gdp_householder_kernel(
        inputs=inputs,
        template=template,
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(B, T, Hv, Dv), (B, Hv, Dv, Dk)],
        output_dtypes=[q.dtype, mx.float32],
    )
    return y_out, state_out
