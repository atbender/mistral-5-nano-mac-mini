"""Mapping from Mistral consolidated safetensors tensor names to NemoChonk MLX."""

import re
from typing import Optional, Sequence

_SUBLAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_CONNECTION_RE = re.compile(
    r"^(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader\.|writer\.|writer\.discount\.)|_reader\.)"
    r"(read|write|retention)_logit$"
)
_EXPERT_RE = re.compile(r"^experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")

_IGNORED_PREFIXES = (
    "mtp_",
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_projection.",
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)


def map_sublayer_name(rest: str) -> Optional[str]:
    """Map the suffix after `layers.<sublayer_idx>.` to our MLX DecoderLayer attribute path."""
    # Ignore MXFP8 activation/weight qscales (non-expert weights are already BF16 in HF safetensors)
    if rest.endswith(".qscale_weight"):
        return None

    m_conn = _CONNECTION_RE.match(rest)
    if m_conn is not None:
        branch, kind = m_conn.groups()
        if branch == "attention":
            return f"attention_wide_residual.{kind}_logit"
        if branch == "ffn":
            return f"ffn_wide_residual.{kind}_logit"
        return f"mlp.shortcut_wide_residual.{kind}_logit"

    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest.removeprefix("attention_norm.")
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest.removeprefix("ffn_norm.")
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest.removeprefix("shortcut_moe_pre_norm.")

    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest == "attention.o_norm.weight":
        return "self_attn.o_norm_weight"
    if rest.startswith("attention."):
        return "self_attn." + rest.removeprefix("attention.")

    if rest.startswith("ffn.ffn."):
        return "mlp." + rest.removeprefix("ffn.ffn.")
    if rest.startswith("feed_forward."):
        return "mlp." + rest.removeprefix("feed_forward.")

    if rest.startswith(
        (
            "gate.",
            "router_biases",
            "routed_expert_",
            "shared_experts.",
            "experts.",
        )
    ):
        return f"mlp.{rest}"

    return rest


def map_mistral_key(name: str, sublayer_blocks: Sequence[int]) -> Optional[str]:
    """Map a Mistral consolidated safetensors tensor key to MLX model parameter path.

    Returns None for weights intentionally skipped in text-only v1 (MTP, vision, qscale_weight).
    Note: individual expert tensors `layers.<sublayer>.experts.<e>.w1/w2.weight[_scale]`
    and conv1d tensors `q_conv1d`/`k_conv1d`/`v_conv1d` are merged during conversion.
    """
    if name.startswith(_IGNORED_PREFIXES) or ".image_tokens_fake_quantizer" in name:
        return None
    if name.endswith(".qscale_weight"):
        return None

    if name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return "model.embed_tokens.weight"
    if name == "norm.weight":
        return "model.norm.weight"
    if name == "output.weight":
        return "lm_head.weight"
    if name == "wide_residual_readout.read_logit":
        return "model.wide_residual_readout.read_logit"

    m = _SUBLAYER_RE.match(name)
    if m is not None:
        sublayer_idx = int(m.group(1))
        block_idx = sublayer_blocks[sublayer_idx]
        mapped = map_sublayer_name(m.group(2))
        if mapped is None:
            return None
        return f"model.layers.{block_idx}.{mapped}"

    return name
