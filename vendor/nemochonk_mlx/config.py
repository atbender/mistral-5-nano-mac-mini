"""Configuration dataclass and hybrid layer pattern parser for NemoChonk / Mistral 5."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


_HYBRID_MIXER_SYMBOLS = {
    "M": "linear_attention",
    "*": "full_attention",
}
_HYBRID_FFN_SYMBOLS = {
    "-": "dense",
    "E": "moe",
}


def parse_hybrid_layer_pattern(pattern: str) -> Tuple[List[str], List[str]]:
    """Split a hybrid sublayer pattern into decoder blocks (one mixer + optional FFN)."""
    mixers: List[str] = []
    ffns: List[str] = []
    for idx, symbol in enumerate(pattern):
        if symbol in _HYBRID_MIXER_SYMBOLS:
            mixers.append(_HYBRID_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _HYBRID_FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _HYBRID_FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected symbol {symbol!r} at pos {idx} in pattern {pattern!r}"
            )
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> List[int]:
    """Map each sublayer index (0..len(pattern)-1) to its decoder block index."""
    blocks: List[int] = []
    block = -1
    for symbol in pattern:
        if symbol in _HYBRID_MIXER_SYMBOLS:
            block += 1
        blocks.append(block)
    return blocks


@dataclass(frozen=True)
class LayerSpec:
    layer_idx: int
    mixer_type: str  # "linear_attention" or "full_attention"
    ffn_type: str  # "none", "dense", or "moe"
    use_sparse: bool
    has_indexer: bool

    @property
    def is_linear_attention(self) -> bool:
        return self.mixer_type == "linear_attention"

    @property
    def is_moe(self) -> bool:
        return self.ffn_type == "moe"

    @property
    def has_ffn(self) -> bool:
        return self.ffn_type != "none"


@dataclass
class ModelArgs:
    model_type: str = "mistral_large5"
    hidden_size: int = 3072
    num_hidden_layers: int = 37  # derived from hybrid_layer_pattern
    intermediate_size: int = 12288
    num_attention_heads: int = 16
    num_key_value_heads: int = 1
    head_dim: int = 256
    vocab_size: int = 262144
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 1048576
    hybrid_layer_pattern: str = (
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    )
    activation_tanh_clamp_scale: float = 16.0
    unemb_logits_in_fp32: bool = True

    # Wide residual
    num_residual_streams: int = 3
    wide_residual_max_forget: float = 0.1

    # GDP (Gated DeltaProduct) linear attention
    linear_num_key_heads: int = 24
    linear_num_value_heads: int = 24
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    linear_decay_lower_bound: Optional[float] = None

    # DSA (Sparse MQA + Lightning Indexer)
    index_topk: Optional[int] = 2048
    index_n_heads: int = 4
    index_head_dim: int = 128
    indexer_norm_eps: float = 1e-6
    dsa_sharing: Optional[str] = None

    # Shortcut Latent MoE
    n_routed_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 4096
    moe_latent_size: int = 768
    n_shared_experts: int = 1
    routed_scaling_factor: float = 3.16
    use_load_balancing_bias: bool = True
    router_bias_space: str = "score"

    # Optional quantization metadata (MLX format)
    quantization: Optional[Dict[str, Any]] = None

    def get_layer_specs(self) -> List[LayerSpec]:
        mixers, ffns = parse_hybrid_layer_pattern(self.hybrid_layer_pattern)
        sublayer_blocks = blocks_of_sublayers(self.hybrid_layer_pattern)

        # Resolve per-block indexer sharing from sublayer-level dsa.sharing string
        block_sharing: Optional[List[str]] = None
        if self.dsa_sharing is not None:
            sublayer_modes = [m.strip() for m in self.dsa_sharing.split(",")]
            block_sharing = ["off"] * len(mixers)
            for sub_idx, mode in enumerate(sublayer_modes):
                if sub_idx < len(sublayer_blocks) and mode != "off":
                    block_sharing[sublayer_blocks[sub_idx]] = mode

        specs: List[LayerSpec] = []
        for i in range(len(mixers)):
            mixer = mixers[i]
            if self.index_topk is None or mixer != "full_attention":
                use_sparse = False
                has_indexer = False
            elif block_sharing is not None:
                mode = block_sharing[i]
                use_sparse = mode in ("full", "shared")
                has_indexer = mode == "full"
            else:
                use_sparse = True
                has_indexer = True
            specs.append(
                LayerSpec(
                    layer_idx=i,
                    mixer_type=mixer,
                    ffn_type=ffns[i],
                    use_sparse=use_sparse,
                    has_indexer=has_indexer,
                )
            )
        return specs

    @classmethod
    def from_mistral_params(cls, params: Dict[str, Any]) -> "ModelArgs":
        """Build ModelArgs directly from Mistral's `params.json`."""
        pattern = params["hybrid_layer_pattern"]
        mixers, _ = parse_hybrid_layer_pattern(pattern)
        moe = params.get("moe", {})
        gdp = params.get("gdp", {})
        dsa = params.get("dsa", {})
        wide_res = params.get("residual", {}).get("wide_residual", {})
        decay_cfg = gdp.get("decay", {})

        return cls(
            hidden_size=params["dim"],
            num_hidden_layers=len(mixers),
            intermediate_size=params["hidden_dim"],
            num_attention_heads=params["n_heads"],
            num_key_value_heads=params["n_kv_heads"],
            head_dim=params["head_dim"],
            vocab_size=params["vocab_size"],
            rms_norm_eps=params.get("norm_eps", 1e-5),
            tie_word_embeddings=params.get("tied_embeddings", False),
            max_position_embeddings=params.get("max_position_embeddings", 1048576),
            hybrid_layer_pattern=pattern,
            activation_tanh_clamp_scale=params.get(
                "squared_relu_tanh_clamp_scale", 16.0
            ),
            unemb_logits_in_fp32=params.get("unemb_logits_in_fp32", True),
            num_residual_streams=wide_res.get("num_residuals", 3),
            wide_residual_max_forget=wide_res.get("retention", {}).get(
                "max_forget", 0.1
            ),
            linear_num_key_heads=gdp.get("n_qk_heads", 24),
            linear_num_value_heads=gdp.get("n_v_heads", 24),
            linear_key_head_dim=gdp.get("qk_head_dim", 128),
            linear_value_head_dim=gdp.get("v_head_dim", 64),
            linear_conv_kernel_dim=gdp.get("conv_kernel_size", 4),
            linear_num_householder=gdp.get("num_householder", 3),
            linear_decay_lower_bound=decay_cfg.get("lower_bound", None),
            index_topk=dsa.get("topk", None),
            index_n_heads=dsa.get("n_heads", 4),
            index_head_dim=dsa.get("head_dim", 128),
            indexer_norm_eps=dsa.get("norm_eps", 1e-6),
            dsa_sharing=dsa.get("sharing", None),
            n_routed_experts=moe.get("num_experts", 512),
            num_experts_per_tok=moe.get("num_experts_per_tok", 10),
            moe_intermediate_size=moe.get("expert_hidden_dim", 4096),
            moe_latent_size=moe.get("expert_latent_dim", 768),
            n_shared_experts=moe.get("num_shared_experts", 1),
            routed_scaling_factor=moe.get("routed_scale", 3.16),
            use_load_balancing_bias=moe.get("use_load_balancing_bias", True),
            router_bias_space=moe.get("router_bias_space", "score"),
        )

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelArgs":
        if "dim" in d and "hidden_size" not in d:
            return cls.from_mistral_params(d)
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)
