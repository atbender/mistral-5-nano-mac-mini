"""Loading utilities for converted NemoChonk MLX models (BF16, MXFP4, or Q3-Mixed)."""

import json
from pathlib import Path
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn

from .config import ModelArgs
from .model import Model


def apply_quantization_structure(model: Model, quant_cfg: dict) -> None:
    """Replace Linear / SwitchLinear layers with their quantized counterparts
    according to `config.json["quantization"]` before calling `load_weights()`.
    """
    if not quant_cfg:
        return

    mode = quant_cfg.get("preset", "mxfp4")

    if mode == "mxfp4":
        # Routed experts in native MXFP4 (4-bit, group_size=32, mode='mxfp4')
        nn.quantize(
            model,
            group_size=32,
            bits=4,
            mode="mxfp4",
            class_predicate=lambda p, m: ".experts." in p and hasattr(m, "to_quantized"),
        )
        # Optional: quantize non-expert trunk (affine 4-bit or MXFP8 8-bit)
        non_expert_bits = quant_cfg.get("non_expert_bits")
        if non_expert_bits is not None:
            ne_mode = quant_cfg.get("non_expert_mode", "affine")
            gs = quant_cfg.get("non_expert_group_size", 32 if ne_mode == "mxfp8" else 64)
            nn.quantize(
                model,
                group_size=gs,
                bits=non_expert_bits,
                mode=ne_mode,
                class_predicate=lambda p, m: _is_quantizable_non_expert(p, m, gs),
            )
    elif mode == "q3-mixed":
        # Routed experts en 3-bit affine (group_size=64) pour tenir dans 64 Go de RAM
        expert_bits = quant_cfg.get("expert_bits", 3)
        expert_gs = quant_cfg.get("expert_group_size", 64)
        non_expert_bits = quant_cfg.get("non_expert_bits", 4)
        non_expert_gs = quant_cfg.get("non_expert_group_size", 64)

        nn.quantize(
            model,
            group_size=expert_gs,
            bits=expert_bits,
            mode="affine",
            class_predicate=lambda p, m: ".experts." in p and hasattr(m, "to_quantized"),
        )
        nn.quantize(
            model,
            group_size=non_expert_gs,
            bits=non_expert_bits,
            mode="affine",
            class_predicate=lambda p, m: _is_quantizable_non_expert(
                p, m, non_expert_gs
            ),
        )
    else:
        raise ValueError(f"Unknown quantization preset: {mode!r}")


def _is_quantizable_non_expert(path: str, module: nn.Module, group_size: int) -> bool:
    """Select quantizable non-expert linear / embedding layers.

    Keeps sensitive layers in full precision (BF16/FP32): routers (`gate`), small
    GDP projections (`w_decay_beta`), indexer `wk_weights_proj`, norms, and Conv1d.
    """
    if ".experts." in path:
        return False
    if not hasattr(module, "to_quantized"):
        return False
    skip_suffixes = (
        ".gate",
        ".w_decay_beta",
        ".wk_weights_proj",
    )
    if path.endswith(skip_suffixes):
        return False
    w = getattr(module, "weight", None)
    if w is None or w.ndim < 2:
        return False
    return (w.shape[-1] % group_size) == 0


def load_model(model_dir: str | Path, lazy: bool = False) -> Tuple[Model, ModelArgs]:
    """Load a converted NemoChonk MLX directory (`config.json` + `model-*.safetensors`)."""
    model_dir = Path(model_dir)
    cfg_dict = json.loads((model_dir / "config.json").read_text())
    args = ModelArgs.from_dict(cfg_dict)
    model = Model(args)

    if args.quantization:
        apply_quantization_structure(model, args.quantization)

    _AUX_FILES = {"mtp.safetensors", "vision.safetensors"}
    weight_files = sorted(
        wf for wf in model_dir.glob("*.safetensors") if wf.name not in _AUX_FILES
    )
    if not weight_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    _VISION_PREFIXES = (
        "vision_encoder.",
        "patch_merger.",
        "pre_mm_projector_norm.",
        "vision_language_adapter.",
    )
    weights = {}
    for wf in weight_files:
        for k, v in mx.load(str(wf)).items():
            if not k.startswith(_VISION_PREFIXES):
                weights[k] = v

    model.load_weights(list(weights.items()), strict=True)
    if not lazy:
        mx.eval(model.parameters())
    return model, args
