"""MLX implementation of Mistral 5 Nano Preview (NemoChonk-95B-A7B).

Apple Silicon / Metal optimizations:
- Custom Metal kernels (`nemochonk_mlx.kernels`):
  * `clamped_relu2_metal` (single fused kernel)
  * `gated_group_rms_norm_metal` (single fused kernel with `simd_sum`)
- Fused GEMM projections (matching Mistral's vLLM reference):
  * GDP: `wqkv_gate` (1 GEMM instead of 4) + `w_decay_beta` (1 GEMM instead of 2)
  * DSA: `qkv_proj` (1 GEMM instead of 3) + `indexer.wk_weights_proj` (1 GEMM instead of 2)
- Native MLX Metal `gated_delta_kernel` (Gated DeltaProduct H=3)
- `SwitchLinear` / `QuantizedSwitchLinear` (`gather_qmm` Metal) for 512 routed experts
"""

from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.cache import ArraysCache, KVCache, QuantizedKVCache
from mlx_lm.models.gated_delta import (
    compute_g,
    compute_lower_bound_g,
    gated_delta_kernel,
    gated_delta_ops,
    normalize_qk,
)
from mlx_lm.models.switch_layers import SwitchLinear

from .config import LayerSpec, ModelArgs
from .kernels import (
    clamped_relu2_metal,
    gated_group_rms_norm_metal,
    gdp_householder_metal,
    moe_route_compiled,
    wide_residual_read_compiled,
    wide_residual_read_rmsnorm_metal,
    wide_residual_write_compiled,
)


def clamped_relu2(x: mx.array, clamp_scale: float = 16.0) -> mx.array:
    """Apply `relu(scale * tanh(x.float() / scale)).square().to(x.dtype)` via Metal kernel."""
    return clamped_relu2_metal(x, clamp_scale)


class WideResidualReadout(nn.Module):
    """Mixes the `num_residuals` streams into one `[..., hidden_size]` tensor."""

    def __init__(self, num_residuals: int):
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = mx.zeros((num_residuals,), dtype=mx.float32)

    def __call__(self, streams: mx.array) -> mx.array:
        return wide_residual_read_compiled(streams, self.read_logit)

    def read_normed(self, streams: mx.array, norm: nn.RMSNorm) -> mx.array:
        return wide_residual_read_rmsnorm_metal(
            streams, self.read_logit, norm.weight, norm.eps
        )


class WideResidualConnection(WideResidualReadout):
    """Reads a sublayer's input from the residual streams and writes its output."""

    def __init__(self, num_residuals: int, max_forget: float):
        super().__init__(num_residuals)
        self.max_forget = max_forget
        self.write_logit = mx.zeros((num_residuals,), dtype=mx.float32)
        self.retention_logit = mx.zeros((num_residuals,), dtype=mx.float32)

    def write(self, streams: mx.array, update: mx.array) -> mx.array:
        return wide_residual_write_compiled(
            streams, update, self.write_logit, self.retention_logit, self.max_forget
        )


class ClampedReLU2FeedForward(nn.Module):
    """Non-gated MLP with tanh-clamped squared-ReLU activation."""

    def __init__(self, hidden_size: int, intermediate_size: int, clamp_scale: float):
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(clamped_relu2_metal(self.w1(x), self.clamp_scale))


class SwitchClampedReLU2MLP(nn.Module):
    """Batched routed experts (w1 -> clamped_relu2 -> w2) using MLX SwitchLinear."""

    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        clamp_scale: float,
    ):
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = SwitchLinear(input_dims, hidden_dims, num_experts, bias=False)
        self.w2 = SwitchLinear(hidden_dims, input_dims, num_experts, bias=False)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        # x: [B, T, latent_dim], indices: [B, T, top_k]
        x = mx.expand_dims(x, (-2, -3))
        if indices.size >= 64:
            flat_idx = indices.reshape(-1)
            order = mx.argsort(flat_idx)
            inv_order = mx.argsort(order)
            idx_sorted = flat_idx[order]
            tok_order = order // indices.shape[-1]
            x_flat = x.reshape(-1, 1, x.shape[-1])[tok_order]
            h = clamped_relu2_metal(
                self.w1(x_flat, idx_sorted, sorted_indices=True), self.clamp_scale
            )
            out = self.w2(h, idx_sorted, sorted_indices=True)
            return out[inv_order].reshape(*indices.shape, x.shape[-1])
        else:
            h = clamped_relu2_metal(
                self.w1(x, indices, sorted_indices=False), self.clamp_scale
            )
            return self.w2(h, indices, sorted_indices=False).squeeze(-2)


class MistralLatentMoE(nn.Module):
    """Shortcut Latent MoE: routed branch reads pre-mixer residual, shared reads post-mixer."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_experts = args.n_routed_experts
        self.top_k = args.num_experts_per_tok
        self.routed_scale = args.routed_scaling_factor
        self.bias_space = args.router_bias_space
        self.use_load_balancing_bias = args.use_load_balancing_bias

        self.shortcut_wide_residual = WideResidualReadout(args.num_residual_streams)
        self.shortcut_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

        self.gate = nn.Linear(args.hidden_size, args.n_routed_experts, bias=False)
        if self.use_load_balancing_bias:
            self.router_biases = mx.zeros((args.n_routed_experts,), dtype=mx.float32)

        self.routed_expert_down_proj = nn.Linear(
            args.hidden_size, args.moe_latent_size, bias=False
        )
        self.experts = SwitchClampedReLU2MLP(
            input_dims=args.moe_latent_size,
            hidden_dims=args.moe_intermediate_size,
            num_experts=args.n_routed_experts,
            clamp_scale=args.activation_tanh_clamp_scale,
        )
        self.routed_expert_norm = nn.RMSNorm(
            args.moe_latent_size, eps=args.rms_norm_eps
        )
        self.routed_expert_up_proj = nn.Linear(
            args.moe_latent_size, args.hidden_size, bias=False
        )

        self.shared_experts = ClampedReLU2FeedForward(
            hidden_size=args.hidden_size,
            intermediate_size=args.moe_intermediate_size * args.n_shared_experts,
            clamp_scale=args.activation_tanh_clamp_scale,
        )

    def _route(self, shortcut: mx.array) -> Tuple[mx.array, mx.array]:
        logits = self.gate(shortcut.astype(mx.float32))
        inds, weights = moe_route_compiled(
            logits,
            self.router_biases if self.use_load_balancing_bias else None,
            self.top_k,
            self.routed_scale,
            self.bias_space == "logit",
        )
        return inds, weights.astype(shortcut.dtype)

    def __call__(self, ffn_input: mx.array, shortcut_input: mx.array) -> mx.array:
        inds, weights = self._route(shortcut_input)
        z = self.routed_expert_down_proj(shortcut_input)
        expert_outs = self.experts(z, inds)
        routed = mx.sum(expert_outs * weights[..., None], axis=-2)
        routed = self.routed_expert_up_proj(self.routed_expert_norm(routed))
        shared = self.shared_experts(ffn_input)
        return routed + shared


class MistralGDPAttention(nn.Module):
    """Gated DeltaProduct (GDP) linear attention with fused GEMMs & Metal kernels."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.num_k_heads = args.linear_num_key_heads
        self.num_v_heads = args.linear_num_value_heads
        self.head_k_dim = args.linear_key_head_dim
        self.head_v_dim = args.linear_value_head_dim
        self.num_householder = args.linear_num_householder
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.decay_lower_bound = args.linear_decay_lower_bound
        self.rms_norm_eps = args.rms_norm_eps

        self.q_dim = self.num_k_heads * self.head_k_dim
        self.k_dim = self.num_k_heads * self.num_householder * self.head_k_dim
        self.v_dim = self.num_v_heads * self.num_householder * self.head_v_dim
        self.output_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim

        # Fused projections (2 GEMMs instead of 6!)
        self.wqkv_gate = nn.Linear(
            self.hidden_size, self.conv_dim + self.output_dim, bias=False
        )
        self.w_decay_beta = nn.Linear(
            self.hidden_size,
            self.num_v_heads * (1 + self.num_householder),
            bias=False,
        )
        self.wo = nn.Linear(self.output_dim, self.hidden_size, bias=False)

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )

        self.A_log = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.o_norm_weight = mx.ones((self.output_dim,), dtype=mx.float32)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[ArraysCache] = None,
        verify_snapshots: Optional[List[Tuple[mx.array, mx.array]]] = None,
    ) -> mx.array:
        B, T, _ = x.shape

        qkv_gate = self.wqkv_gate(x)
        mixed_qkv, gate = mx.split(qkv_gate, [self.conv_dim], axis=-1)

        decay_beta = self.w_decay_beta(x)
        decay, beta_logits = mx.split(decay_beta, [self.num_v_heads], axis=-1)

        # Causal depthwise Conv1d + SiLU with state cache
        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (B, self.conv_kernel_size - 1, self.conv_dim), dtype=mixed_qkv.dtype
            )
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            cache[0] = conv_input[:, -(self.conv_kernel_size - 1) :, :]

        mixed_qkv = nn.silu(self.conv1d(conv_input))

        q, k, v = mx.split(
            mixed_qkv, [self.q_dim, self.q_dim + self.k_dim], axis=-1
        )
        q = q.reshape(B, T, self.num_k_heads, self.head_k_dim)
        k = k.reshape(B, T, self.num_k_heads, self.num_householder, self.head_k_dim)
        v = v.reshape(B, T, self.num_v_heads, self.num_householder, self.head_v_dim)

        inv_scale = self.head_k_dim**-0.5
        q_norm, k_norm = normalize_qk(q, k, inv_scale=inv_scale, eps=1e-6)

        if self.decay_lower_bound is None:
            g_tok = compute_g(self.A_log, decay, self.dt_bias)
        else:
            g_tok = compute_lower_bound_g(
                self.A_log, decay, self.dt_bias, self.decay_lower_bound
            )
        beta_tok = mx.sigmoid(beta_logits.astype(mx.float32)).reshape(
            B, T, self.num_v_heads, self.num_householder
        )

        state = cache[1] if (cache is not None and cache[1] is not None) else None
        if state is None:
            state = mx.zeros(
                (B, self.num_v_heads, self.head_v_dim, self.head_k_dim),
                dtype=mx.float32,
            )

        use_metal_kernel = (
            mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and self.head_k_dim >= 32
            and self.head_k_dim % 32 == 0
        )

        if use_metal_kernel:
            if verify_snapshots is not None and T > 1:
                out, new_state, state_snaps = gdp_householder_metal(
                    q_norm, k_norm, v, g_tok, beta_tok, state, return_snapshots=True
                )
                k_len = self.conv_kernel_size - 1
                for t in range(T):
                    verify_snapshots.append(
                        (conv_input[:, t + 1 : t + 1 + k_len, :], state_snaps[:, t])
                    )
            else:
                out, new_state = gdp_householder_metal(
                    q_norm, k_norm, v, g_tok, beta_tok, state
                )
        else:
            H = self.num_householder
            if H == 1:
                q_exp = q_norm
                k_exp = k_norm.squeeze(-2)
                v_exp = v.squeeze(-2)
                g_exp = g_tok
                beta_exp = beta_tok.squeeze(-1)
            else:
                zeros_q = mx.zeros(
                    (B, T, H - 1, self.num_k_heads, self.head_k_dim), dtype=q_norm.dtype
                )
                q_exp = mx.concatenate(
                    [zeros_q, q_norm[:, :, None, :, :]], axis=2
                ).reshape(B, T * H, self.num_k_heads, self.head_k_dim)
                k_exp = k_norm.transpose(0, 1, 3, 2, 4).reshape(
                    B, T * H, self.num_k_heads, self.head_k_dim
                )
                v_exp = v.transpose(0, 1, 3, 2, 4).reshape(
                    B, T * H, self.num_v_heads, self.head_v_dim
                )
                ones_g = mx.ones((B, T, H - 1, self.num_v_heads), dtype=g_tok.dtype)
                g_exp = mx.concatenate([g_tok[:, :, None, :], ones_g], axis=2).reshape(
                    B, T * H, self.num_v_heads
                )
                beta_exp = beta_tok.transpose(0, 1, 3, 2).reshape(
                    B, T * H, self.num_v_heads
                )

            if verify_snapshots is not None and T > 1:
                outs = []
                cur_state = state
                k_len = self.conv_kernel_size - 1
                for t in range(T):
                    s0, s1 = t * H, (t + 1) * H
                    o_t, cur_state = gated_delta_ops(
                        q_exp[:, s0:s1],
                        k_exp[:, s0:s1],
                        v_exp[:, s0:s1],
                        g_exp[:, s0:s1],
                        beta_exp[:, s0:s1],
                        cur_state,
                        None,
                    )
                    outs.append(o_t[:, -1:, :, :] if H > 1 else o_t)
                    conv_snap_t = conv_input[:, t + 1 : t + 1 + k_len, :]
                    verify_snapshots.append((conv_snap_t, cur_state))
                out = mx.concatenate(outs, axis=1)
                new_state = cur_state
            else:
                out_exp, new_state = gated_delta_ops(
                    q_exp, k_exp, v_exp, g_exp, beta_exp, state, None
                )
                if H > 1:
                    out = out_exp.reshape(B, T, H, self.num_v_heads, self.head_v_dim)[
                        :, :, -1, :, :
                    ]
                else:
                    out = out_exp

        if cache is not None:
            cache[1] = new_state

        out = out.reshape(B, T, self.output_dim).astype(x.dtype)
        out = gated_group_rms_norm_metal(
            out,
            gate,
            self.o_norm_weight,
            num_heads=self.num_v_heads,
            head_dim=self.head_v_dim,
            eps=self.rms_norm_eps,
        )
        return self.wo(out)


class MistralLarge5Indexer(nn.Module):
    """DSA Lightning Indexer (NoPE, 4 heads, head_dim=128) with fused wk+weights_proj."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.topk = args.index_topk or 2048
        self.weights_scale = (self.head_dim**-0.5) * (self.n_heads**-0.5)

        self.q_input_norm = nn.LayerNorm(args.hidden_size, eps=args.indexer_norm_eps)
        self.wq_b = nn.Linear(
            args.hidden_size, self.n_heads * self.head_dim, bias=False
        )
        # Fused wk + weights_proj (1 GEMM instead of 2)
        self.wk_weights_proj = nn.Linear(
            args.hidden_size, self.head_dim + self.n_heads, bias=False
        )
        self.k_norm = nn.LayerNorm(self.head_dim, eps=args.indexer_norm_eps)

    def __call__(
        self,
        x: mx.array,
        k_cache: Optional[mx.array] = None,
    ) -> Tuple[Optional[mx.array], mx.array]:
        B, T, _ = x.shape
        q = (
            self.wq_b(self.q_input_norm(x))
            .reshape(B, T, self.n_heads, self.head_dim)
            .swapaxes(1, 2)
        )  # [B, H, T, D]
        kw = self.wk_weights_proj(x)
        k_raw, w_raw = mx.split(kw, [self.head_dim], axis=-1)
        k_new = self.k_norm(k_raw)[:, None, :, :]  # [B, 1, T, D]

        if k_cache is not None:
            k_all = mx.concatenate([k_cache, k_new], axis=2)
        else:
            k_all = k_new

        S = k_all.shape[2]
        if S <= self.topk:
            return None, k_all

        # Fast matmul: [B, H, T, D] @ [B, 1, D, S] -> [B, H, T, S]
        dots = q.astype(mx.float32) @ k_all.astype(mx.float32).swapaxes(-1, -2)
        w = (
            w_raw.astype(mx.float32) * self.weights_scale
        ).swapaxes(1, 2)[..., None]  # [B, H, T, 1]
        scores = mx.sum(mx.maximum(dots, 0.0) * w, axis=1)  # [B, T, S]

        q_pos = mx.arange(S - T, S)[:, None]
        k_pos = mx.arange(S)[None, :]
        scores = mx.where((k_pos <= q_pos)[None, :, :], scores, -mx.inf)

        topk_idx = mx.argpartition(-scores, kth=self.topk - 1, axis=-1)[
            ..., : self.topk
        ]
        return topk_idx, k_all


class MistralSparseMQAAttention(nn.Module):
    """Sparse MQA Full Attention (NoPE, 16 Q heads, 1 KV head, head_dim=256) with fused qkv_proj."""

    def __init__(self, args: ModelArgs, has_indexer: bool):
        super().__init__()
        self.num_heads = args.num_attention_heads
        self.num_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5

        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        # Fused QKV projection (1 GEMM instead of 3!)
        self.qkv_proj = nn.Linear(
            args.hidden_size, self.q_size + 2 * self.kv_size, bias=False
        )
        self.wo = nn.Linear(self.q_size, args.hidden_size, bias=False)
        self.indexer = MistralLarge5Indexer(args) if has_indexer else None

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        indexer_cache: Optional[Dict[str, mx.array]] = None,
    ) -> mx.array:
        B, T, _ = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = mx.split(qkv, [self.q_size, self.q_size + self.kv_size], axis=-1)
        q = q.reshape(B, T, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        is_quant_kv = isinstance(cache, QuantizedKVCache)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        topk_idx = None
        if self.indexer is not None:
            prev_k = indexer_cache.get("k") if indexer_cache is not None else None
            topk_idx, new_k = self.indexer(x, prev_k)
            if indexer_cache is not None:
                indexer_cache["k"] = new_k

        S = k[0].shape[2] if is_quant_kv else k.shape[2]
        if topk_idx is None:
            if is_quant_kv:
                k = mx.dequantize(*k, group_size=cache.group_size, bits=cache.bits)
                v = mx.dequantize(*v, group_size=cache.group_size, bits=cache.bits)
            attn_mask = mask if mask is not None else ("causal" if T > 1 else None)
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=attn_mask
            )
        else:
            b_idx = mx.arange(B)[:, None, None]
            if is_quant_kv:
                def _gather_dequant(q_tup):
                    w, sc, bi = q_tup
                    return mx.dequantize(
                        w[:, 0][b_idx, topk_idx],
                        sc[:, 0][b_idx, topk_idx],
                        bi[:, 0][b_idx, topk_idx],
                        group_size=cache.group_size,
                        bits=cache.bits,
                    )

                k_sel = _gather_dequant(k)
                v_sel = _gather_dequant(v)
            else:
                k_sel = k[:, 0][b_idx, topk_idx]  # [B, T, topk, D]
                v_sel = v[:, 0][b_idx, topk_idx]
            q_t = q.transpose(0, 2, 1, 3)  # [B, T, H, D]
            scores = (q_t @ k_sel.swapaxes(-1, -2)) * self.scale
            q_pos = mx.arange(S - T, S)[None, :, None]
            valid = topk_idx <= q_pos
            scores = mx.where(valid[:, :, None, :], scores, -mx.inf)
            probs = mx.softmax(scores.astype(mx.float32), axis=-1).astype(q.dtype)
            out = (probs @ v_sel).transpose(0, 2, 1, 3)

        out = out.transpose(0, 2, 1, 3).reshape(B, T, self.q_size)
        return self.wo(out)


class MistralLarge5DecoderLayer(nn.Module):
    """One fused ML5 wide-residual block: mixer (GDP or DSA) + optional FFN/MoE."""

    def __init__(self, args: ModelArgs, spec: LayerSpec):
        super().__init__()
        self.spec = spec
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.attention_wide_residual = WideResidualConnection(
            args.num_residual_streams, args.wide_residual_max_forget
        )

        if spec.is_linear_attention:
            self.self_attn = MistralGDPAttention(args)
        else:
            self.self_attn = MistralSparseMQAAttention(args, has_indexer=spec.has_indexer)

        self.mlp: Optional[nn.Module] = None
        if spec.has_ffn:
            self.post_attention_layernorm = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.ffn_wide_residual = WideResidualConnection(
                args.num_residual_streams, args.wide_residual_max_forget
            )
            if spec.is_moe:
                self.mlp = MistralLatentMoE(args)
            else:
                self.mlp = ClampedReLU2FeedForward(
                    hidden_size=args.hidden_size,
                    intermediate_size=args.intermediate_size,
                    clamp_scale=args.activation_tanh_clamp_scale,
                )

    def __call__(
        self,
        streams: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        indexer_cache: Optional[Dict[str, mx.array]] = None,
        verify_snapshots: Optional[List[Tuple[mx.array, mx.array]]] = None,
    ) -> mx.array:
        attn_in = self.attention_wide_residual.read_normed(streams, self.input_layernorm)

        shortcut_in = None
        if isinstance(self.mlp, MistralLatentMoE):
            shortcut_in = self.mlp.shortcut_wide_residual.read_normed(
                streams, self.mlp.shortcut_norm
            )

        if self.spec.is_linear_attention:
            attn_out = self.self_attn(
                attn_in, mask=mask, cache=cache, verify_snapshots=verify_snapshots
            )
        else:
            attn_out = self.self_attn(
                attn_in, mask=mask, cache=cache, indexer_cache=indexer_cache
            )

        streams = self.attention_wide_residual.write(streams, attn_out)

        if self.mlp is not None:
            ffn_in = self.ffn_wide_residual.read_normed(
                streams, self.post_attention_layernorm
            )
            if isinstance(self.mlp, MistralLatentMoE):
                ffn_out = self.mlp(ffn_in, shortcut_in)
            else:
                ffn_out = self.mlp(ffn_in)
            streams = self.ffn_wide_residual.write(streams, ffn_out)

        return streams


class MistralLarge5Model(nn.Module):
    """Mistral 5 Nano trunk with 3-stream wide residuals and hybrid GDP/DSA layers."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.layer_specs = args.get_layer_specs()
        self.num_residual_streams = args.num_residual_streams

        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            MistralLarge5DecoderLayer(args, spec) for spec in self.layer_specs
        ]
        self.wide_residual_readout = WideResidualReadout(args.num_residual_streams)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        inputs: Optional[mx.array],
        cache: Optional[List[Any]] = None,
        indexer_caches: Optional[List[Optional[Dict[str, mx.array]]]] = None,
        verify_snapshots: Optional[List[Optional[List[Tuple[mx.array, mx.array]]]]] = None,
        inputs_embeds: Optional[mx.array] = None,
    ) -> mx.array:
        h = inputs_embeds if inputs_embeds is not None else self.embed_tokens(inputs)
        streams = mx.broadcast_to(
            h[:, :, None, :],
            (h.shape[0], h.shape[1], self.num_residual_streams, h.shape[2]),
        )

        if cache is None:
            cache = [None] * len(self.layers)
        if indexer_caches is None:
            indexer_caches = [None] * len(self.layers)
        if verify_snapshots is None:
            verify_snapshots = [None] * len(self.layers)

        for layer, c, ic, vs in zip(self.layers, cache, indexer_caches, verify_snapshots):
            streams = layer(
                streams, mask=None, cache=c, indexer_cache=ic, verify_snapshots=vs
            )

        return self.wide_residual_readout.read_normed(streams, self.norm)


class Model(nn.Module):
    """Top-level CausalLM wrapper compatible with mlx-lm conventions."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = MistralLarge5Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def project_logits(self, hidden: mx.array) -> mx.array:
        if self.args.tie_word_embeddings:
            logits = self.model.embed_tokens.as_linear(hidden)
        else:
            logits = self.lm_head(hidden)
        if self.args.unemb_logits_in_fp32:
            logits = logits.astype(mx.float32)
        return logits

    def forward_with_hidden(
        self,
        inputs: Optional[mx.array],
        cache: Optional[List[Any]] = None,
        indexer_caches: Optional[List[Optional[Dict[str, mx.array]]]] = None,
        verify_snapshots: Optional[List[Optional[List[Tuple[mx.array, mx.array]]]]] = None,
        inputs_embeds: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array]:
        hidden = self.model(
            inputs,
            cache=cache,
            indexer_caches=indexer_caches,
            verify_snapshots=verify_snapshots,
            inputs_embeds=inputs_embeds,
        )
        return self.project_logits(hidden), hidden

    def __call__(
        self,
        inputs: Optional[mx.array],
        cache: Optional[List[Any]] = None,
        indexer_caches: Optional[List[Optional[Dict[str, mx.array]]]] = None,
        inputs_embeds: Optional[mx.array] = None,
    ) -> mx.array:
        logits, _ = self.forward_with_hidden(
            inputs,
            cache=cache,
            indexer_caches=indexer_caches,
            inputs_embeds=inputs_embeds,
        )
        return logits

    def make_cache(
        self, kv_bits: Optional[int] = None, kv_group_size: int = 64
    ) -> List[Any]:
        caches = []
        for spec in self.model.layer_specs:
            if spec.is_linear_attention:
                caches.append(ArraysCache(size=2))
            elif kv_bits is not None:
                caches.append(QuantizedKVCache(group_size=kv_group_size, bits=kv_bits))
            else:
                caches.append(KVCache())
        return caches

    def make_indexer_caches(self) -> List[Optional[Dict[str, mx.array]]]:
        return [
            {} if spec.has_indexer else None for spec in self.model.layer_specs
        ]

    @property
    def layers(self):
        return self.model.layers
