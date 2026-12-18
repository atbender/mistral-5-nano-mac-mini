"""Low-memory streaming converter (< 3 GB peak RAM):
Mistral consolidated MXFP4 safetensors -> optimized NemoChonk MLX safetensors.

GEMM projection fusions applied at conversion time (zero runtime overhead):
- GDP: `wq` + `wk` + `wv` + `wo_gate` -> `wqkv_gate` (1 GEMM instead of 4)
- GDP: `w_decay` + `w_beta` -> `w_decay_beta` (1 GEMM instead of 2)
- GDP: `q_conv1d` + `k_conv1d` + `v_conv1d` -> `conv1d`
- DSA: `wq` + `wk` + `wv` -> `qkv_proj` (1 GEMM instead of 3)
- DSA Indexer: `wk` + `weights_proj` -> `wk_weights_proj` (1 GEMM instead of 2)

Available presets:
- `mxfp4`: Native MXFP4 experts (~48 GB) + BF16 non-experts (~11 GB) = ~59 GB (96/128 GB+ Macs).
- `mxfp4-q4`: Native MXFP4 experts (~48 GB) + 4-bit non-experts (~3.5 GB) = ~51.5 GB.
- `q3-mixed`: 3-bit affine experts (~36 GB) + 4-bit non-experts (~6.3 GB) = ~43.3 GB (64 GB Macs).
"""

import argparse
import gc
import json
import mmap
import shutil
import struct
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import mlx.core as mx
import numpy as np

from nemochonk_mlx.config import ModelArgs, blocks_of_sublayers
from nemochonk_mlx.weights import map_mistral_key


class MmapSafetensorsReader:
    """Pure-Python mmap safetensors reader: zero RAM overhead, native BF16/F16/F32/U8 support."""

    _NP_DTYPES = {
        "U8": np.uint8,
        "F16": np.float16,
        "F32": np.float32,
        "BF16": np.uint16,  # vu ensuite comme mx.bfloat16
    }

    def __init__(self, path: Path):
        self._f = open(path, "rb")
        header_len = struct.unpack("<Q", self._f.read(8))[0]
        self.header = json.loads(self._f.read(header_len).decode("utf-8"))
        self.header.pop("__metadata__", None)
        self.data_offset = 8 + header_len
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)

    def keys(self):
        return self.header.keys()

    def get_numpy(self, key: str) -> np.ndarray:
        info = self.header[key]
        dt = self._NP_DTYPES[info["dtype"]]
        start, end = info["data_offsets"]
        buf = memoryview(self._mm)[self.data_offset + start : self.data_offset + end]
        return np.frombuffer(buf, dtype=dt).reshape(info["shape"])

    def get_mlx(self, key: str) -> mx.array:
        info = self.header[key]
        arr = np.array(self.get_numpy(key), copy=True)
        m = mx.array(arr)
        if info["dtype"] == "BF16":
            m = m.view(mx.bfloat16)
        return m

    def close(self):
        self._mm.close()
        self._f.close()


SKIP_QUANT_SUFFIXES = (
    ".gate.weight",
    ".w_decay_beta.weight",
    ".wk_weights_proj.weight",
)


def _should_quantize_non_expert(mlx_key: str, tensor: mx.array, group_size: int) -> bool:
    if not mlx_key.endswith(".weight"):
        return False
    if tensor.ndim != 2:
        return False
    if mlx_key.endswith(SKIP_QUANT_SUFFIXES):
        return False
    if ".conv1d." in mlx_key or "norm" in mlx_key:
        return False
    return (tensor.shape[-1] % group_size) == 0


def _repack_mxfp4_u8_to_u32(w_u8: np.ndarray) -> mx.array:
    """Convertit un tenseur uint8 [..., K/2] en uint32 [..., K/8] (bit-compatible MLX mxfp4)."""
    w_c = np.ascontiguousarray(w_u8, dtype=np.uint8)
    new_shape = w_c.shape[:-1] + (w_c.shape[-1] // 4,)
    return mx.array(w_c.view(np.uint32).reshape(new_shape))


def _requantize_experts_mxfp4_to_q3(
    w_u8_list: List[np.ndarray],
    s_u8_list: List[np.ndarray],
    bits: int = 3,
    group_size: int = 64,
    batch_size: int = 32,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Déquantifie les experts MXFP4 par lots de `batch_size` et re-quantifie en affine `bits`-bit."""
    q_weights, q_scales, q_biases = [], [], []
    num_experts = len(w_u8_list)
    for start in range(0, num_experts, batch_size):
        end = min(start + batch_size, num_experts)
        w_batch_u8 = np.stack(w_u8_list[start:end], axis=0)
        s_batch_u8 = np.stack(s_u8_list[start:end], axis=0)
        w_u32 = _repack_mxfp4_u8_to_u32(w_batch_u8)
        s_mx = mx.array(np.ascontiguousarray(s_batch_u8, dtype=np.uint8))

        w_bf16 = mx.dequantize(
            w_u32, s_mx, group_size=32, bits=4, mode="mxfp4", dtype=mx.bfloat16
        )
        qw, qs, qb = mx.quantize(w_bf16, group_size=group_size, bits=bits, mode="affine")
        mx.eval(qw, qs, qb)
        q_weights.append(qw)
        q_scales.append(qs)
        q_biases.append(qb)

    w_all = mx.concatenate(q_weights, axis=0)
    s_all = mx.concatenate(q_scales, axis=0)
    b_all = mx.concatenate(q_biases, axis=0)
    mx.eval(w_all, s_all, b_all)
    return w_all, s_all, b_all


class ShardWriter:
    """Écrit des shards safetensors d'environ `max_shard_bytes` chacun en streaming."""

    def __init__(self, output_dir: Path, max_shard_bytes: int = 4_500_000_000):
        self.output_dir = output_dir
        self.max_shard_bytes = max_shard_bytes
        self.buffer: Dict[str, mx.array] = {}
        self.buffer_bytes = 0
        self.shard_idx = 0
        self.weight_map: Dict[str, str] = {}
        self.total_bytes = 0

    def add(self, key: str, arr: mx.array) -> None:
        nbytes = arr.nbytes
        if self.buffer and (self.buffer_bytes + nbytes > self.max_shard_bytes):
            self.flush()
        self.buffer[key] = arr
        self.buffer_bytes += nbytes

    def flush(self) -> None:
        if not self.buffer:
            return
        self.shard_idx += 1
        fname = f"model-{self.shard_idx:05d}.safetensors"
        fpath = self.output_dir / fname
        mx.save_safetensors(str(fpath), self.buffer)
        for k in self.buffer:
            self.weight_map[k] = fname
        self.total_bytes += self.buffer_bytes
        print(
            f"  [shard {self.shard_idx:02d}] saved {fname} "
            f"({len(self.buffer)} tensors, {self.buffer_bytes / 1e9:.2f} GB)"
        )
        self.buffer.clear()
        self.buffer_bytes = 0
        gc.collect()
        mx.clear_cache()

    def finalize(self) -> None:
        self.flush()
        index = {
            "metadata": {"total_size": self.total_bytes},
            "weight_map": self.weight_map,
        }
        (self.output_dir / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2)
        )


def _write_maybe_quant(
    writer: ShardWriter,
    mlx_key: str,
    tensor: mx.array,
    do_quant: bool,
    bits: int,
    group_size: int,
    qmode: str = "affine",
) -> None:
    if do_quant and _should_quantize_non_expert(mlx_key, tensor, group_size):
        base = mlx_key.removesuffix(".weight")
        res = mx.quantize(tensor, group_size=group_size, bits=bits, mode=qmode)
        if len(res) == 3:
            qw, qs, qb = res
            mx.eval(qw, qs, qb)
            writer.add(f"{base}.weight", qw)
            writer.add(f"{base}.scales", qs)
            writer.add(f"{base}.biases", qb)
        else:
            qw, qs = res
            mx.eval(qw, qs)
            writer.add(f"{base}.weight", qw)
            writer.add(f"{base}.scales", qs)
    else:
        mx.eval(tensor)
        writer.add(mlx_key, tensor)


def convert_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    mode: str = "q3-mixed",
    expert_bits: int = 3,
    expert_group_size: int = 64,
    non_expert_bits: int = 4,
    non_expert_group_size: int = 64,
) -> None:
    t0 = time.time()
    dst_dir.mkdir(parents=True, exist_ok=True)

    params = json.loads((src_dir / "params.json").read_text())
    args = ModelArgs.from_mistral_params(params)
    specs = args.get_layer_specs()
    sublayer_blocks = blocks_of_sublayers(args.hybrid_layer_pattern)

    if mode == "mxfp4":
        quant_cfg = {"preset": "mxfp4", "non_expert_bits": None}
    elif mode == "mxfp4-mxfp8":
        quant_cfg = {
            "preset": "mxfp4",
            "non_expert_bits": 8,
            "non_expert_group_size": 32,
            "non_expert_mode": "mxfp8",
        }
    elif mode == "mxfp4-q4":
        quant_cfg = {
            "preset": "mxfp4",
            "non_expert_bits": non_expert_bits,
            "non_expert_group_size": non_expert_group_size,
            "non_expert_mode": "affine",
        }
    elif mode == "q3-mixed":
        quant_cfg = {
            "preset": "q3-mixed",
            "expert_bits": expert_bits,
            "expert_group_size": expert_group_size,
            "non_expert_bits": non_expert_bits,
            "non_expert_group_size": non_expert_group_size,
        }
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    index_path = src_dir / "consolidated.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
    else:
        shard_files = sorted(src_dir.glob("*.safetensors"))
        weight_map = {}
        for sf in shard_files:
            r = MmapSafetensorsReader(sf)
            for k in r.keys():
                weight_map[k] = sf.name
            r.close()

    # Collect logical groups
    direct_keys: List[Tuple[str, str]] = []
    conv_groups: Dict[int, Dict[str, str]] = defaultdict(dict)
    gdp_qkv_gate_groups: Dict[int, Dict[str, str]] = defaultdict(dict)
    gdp_decay_beta_groups: Dict[int, Dict[str, str]] = defaultdict(dict)
    dsa_qkv_groups: Dict[int, Dict[str, str]] = defaultdict(dict)
    idx_kw_groups: Dict[int, Dict[str, str]] = defaultdict(dict)
    expert_groups: Dict[Tuple[int, str], Dict[int, Dict[str, str]]] = defaultdict(
        lambda: defaultdict(dict)
    )

    for src_key in weight_map:
        mlx_key = map_mistral_key(src_key, sublayer_blocks)
        if mlx_key is None:
            continue

        if ".experts." in mlx_key:
            parts = mlx_key.split(".")
            block_idx = int(parts[2])
            exp_idx = int(parts[5])
            proj = parts[6]
            kind = parts[7]
            expert_groups[(block_idx, proj)][exp_idx][kind] = src_key
        elif mlx_key.endswith("_conv1d.weight"):
            parts = mlx_key.split(".")
            conv_groups[int(parts[2])][parts[4]] = src_key
        elif mlx_key.startswith("model.layers."):
            parts = mlx_key.split(".")
            block_idx = int(parts[2])
            is_gdp = specs[block_idx].is_linear_attention
            tail = ".".join(parts[3:])

            if is_gdp and tail in (
                "self_attn.wq.weight",
                "self_attn.wk.weight",
                "self_attn.wv.weight",
                "self_attn.wo_gate.weight",
            ):
                gdp_qkv_gate_groups[block_idx][parts[4]] = src_key
            elif is_gdp and tail in (
                "self_attn.w_decay.weight",
                "self_attn.w_beta.weight",
            ):
                gdp_decay_beta_groups[block_idx][parts[4]] = src_key
            elif (not is_gdp) and tail in (
                "self_attn.wq.weight",
                "self_attn.wk.weight",
                "self_attn.wv.weight",
            ):
                dsa_qkv_groups[block_idx][parts[4]] = src_key
            elif (not is_gdp) and tail in (
                "self_attn.indexer.wk.weight",
                "self_attn.indexer.weights_proj.weight",
            ):
                idx_kw_groups[block_idx][parts[5]] = src_key
            else:
                direct_keys.append((src_key, mlx_key))
        else:
            direct_keys.append((src_key, mlx_key))

    handles: Dict[str, MmapSafetensorsReader] = {}

    def _get_reader(src_key: str) -> MmapSafetensorsReader:
        fname = weight_map[src_key]
        if fname not in handles:
            handles[fname] = MmapSafetensorsReader(src_dir / fname)
        return handles[fname]

    def get_tensor_mx(src_key: str) -> mx.array:
        return _get_reader(src_key).get_mlx(src_key)

    def get_tensor_np(src_key: str) -> np.ndarray:
        return _get_reader(src_key).get_numpy(src_key)

    writer = ShardWriter(dst_dir)
    do_quant_ne = quant_cfg.get("non_expert_bits") is not None
    ne_bits = quant_cfg.get("non_expert_bits", 4)
    ne_gs = quant_cfg.get("non_expert_group_size", 64)
    ne_mode = quant_cfg.get("non_expert_mode", "affine")

    print(f"[1/4] Converting {len(direct_keys)} direct non-expert tensors (mode={mode})...")
    for src_key, mlx_key in sorted(direct_keys, key=lambda x: x[1]):
        # On a 16 GiB machine avoid materializing both a full NumPy and Metal
        # copy of the 1.6 GB vocabulary matrices before quantization.
        if mode=='mxfp4' and mlx_key == 'model.embed_tokens.weight':
            # Keep the original row-major BF16 embedding independent of Metal.
            source = get_tensor_np(src_key)
            assert source.dtype == np.uint16 and source.shape == (262144,3072)
            source.tofile(dst_dir/'embeddings.bf16')
            del source
            continue
        if do_quant_ne and mlx_key in ('model.embed_tokens.weight','lm_head.weight'):
            source = get_tensor_np(src_key)
            assert source.dtype == np.uint16
            parts = []
            for pos in range(0,len(source),4096):
                part = mx.array(source[pos:pos+4096]).view(mx.bfloat16)
                q = mx.quantize(part,group_size=ne_gs,bits=ne_bits,mode=ne_mode)
                mx.eval(*q)
                parts.append(q)
            for kind, chunks in zip(('weight','scales','biases'),zip(*parts)):
                joined = mx.concatenate(chunks,axis=0)
                mx.eval(joined)
                writer.add(mlx_key.removesuffix('weight')+kind,joined)
            del parts,part,q,chunks,joined,source
            writer.flush()
            continue
        t = get_tensor_mx(src_key)
        _write_maybe_quant(writer, mlx_key, t, do_quant_ne, ne_bits, ne_gs, ne_mode)

    print("[2/4] Fusing GEMM projections (wqkv_gate, w_decay_beta, qkv_proj, wk_weights_proj)...")
    for b in sorted(gdp_qkv_gate_groups):
        g = gdp_qkv_gate_groups[b]
        fused = mx.concatenate(
            [get_tensor_mx(g[n]) for n in ("wq", "wk", "wv", "wo_gate")], axis=0
        )
        _write_maybe_quant(
            writer, f"model.layers.{b}.self_attn.wqkv_gate.weight", fused, do_quant_ne, ne_bits, ne_gs, ne_mode
        )

    for b in sorted(gdp_decay_beta_groups):
        g = gdp_decay_beta_groups[b]
        fused = mx.concatenate(
            [get_tensor_mx(g["w_decay"]), get_tensor_mx(g["w_beta"])], axis=0
        )
        _write_maybe_quant(
            writer, f"model.layers.{b}.self_attn.w_decay_beta.weight", fused, do_quant_ne, ne_bits, ne_gs, ne_mode
        )

    for b in sorted(dsa_qkv_groups):
        g = dsa_qkv_groups[b]
        fused = mx.concatenate(
            [get_tensor_mx(g[n]) for n in ("wq", "wk", "wv")], axis=0
        )
        _write_maybe_quant(
            writer, f"model.layers.{b}.self_attn.qkv_proj.weight", fused, do_quant_ne, ne_bits, ne_gs, ne_mode
        )

    for b in sorted(idx_kw_groups):
        g = idx_kw_groups[b]
        fused = mx.concatenate(
            [get_tensor_mx(g["wk"]), get_tensor_mx(g["weights_proj"])], axis=0
        )
        _write_maybe_quant(
            writer,
            f"model.layers.{b}.self_attn.indexer.wk_weights_proj.weight",
            fused,
            do_quant_ne,
            ne_bits,
            ne_gs,
            ne_mode,
        )

    print(f"[3/4] Merging {len(conv_groups)} GDP depthwise Conv1d layers...")
    for block_idx in sorted(conv_groups):
        grp = conv_groups[block_idx]
        merged = mx.concatenate(
            [get_tensor_mx(grp[n]) for n in ("q_conv1d", "k_conv1d", "v_conv1d")], axis=0
        )[..., None]
        mx.eval(merged)
        writer.add(f"model.layers.{block_idx}.self_attn.conv1d.weight", merged)

    print(
        f"[4/4] Converting {len(expert_groups)} routed MoE projection groups "
        f"({args.n_routed_experts} experts each)..."
    )
    for idx_i, (block_idx, proj) in enumerate(sorted(expert_groups), 1):
        exp_map = expert_groups[(block_idx, proj)]
        n_exp = len(exp_map)
        w_list = [get_tensor_np(exp_map[e]["weight"]) for e in range(n_exp)]
        s_list = [get_tensor_np(exp_map[e]["weight_scale"]) for e in range(n_exp)]
        base = f"model.layers.{block_idx}.mlp.experts.{proj}"

        if mode in ("mxfp4", "mxfp4-mxfp8", "mxfp4-q4"):
            w_u32 = _repack_mxfp4_u8_to_u32(np.stack(w_list, axis=0))
            s_mx = mx.array(np.ascontiguousarray(np.stack(s_list, axis=0), dtype=np.uint8))
            mx.eval(w_u32, s_mx)
            writer.add(f"{base}.weight", w_u32)
            writer.add(f"{base}.scales", s_mx)
        else:
            qw, qs, qb = _requantize_experts_mxfp4_to_q3(
                w_list,
                s_list,
                bits=expert_bits,
                group_size=expert_group_size,
                batch_size=32,
            )
            writer.add(f"{base}.weight", qw)
            writer.add(f"{base}.scales", qs)
            writer.add(f"{base}.biases", qb)

        del w_list, s_list
        if idx_i % 4 == 0 or idx_i == len(expert_groups):
            print(f"  MoE progress: {idx_i}/{len(expert_groups)} ({time.time() - t0:.1f}s)")
        gc.collect()
        mx.clear_cache()

    writer.finalize()
    for r in handles.values():
        r.close()

    cfg_out = args.__dict__.copy()
    cfg_out["quantization"] = quant_cfg
    (dst_dir / "config.json").write_text(json.dumps(cfg_out, indent=2))

    for extra in ("tekken.json", "LICENSE.md"):
        if (src_dir / extra).exists():
            shutil.copy2(src_dir / extra, dst_dir / extra)

    print(
        f"Done in {time.time() - t0:.1f}s! "
        f"Total output size: {writer.total_bytes / 1e9:.2f} GB -> {dst_dir}"
    )


def main():
    parser = argparse.ArgumentParser(description="Convert NemoChonk HF checkpoint to MLX")
    parser.add_argument("--src", type=Path, required=True, help="Source HF checkpoint dir")
    parser.add_argument("--dst", type=Path, required=True, help="Output MLX model dir")
    parser.add_argument(
        "--mode",
        choices=["mxfp4", "mxfp4-mxfp8", "mxfp4-q4", "q3-mixed"],
        default="q3-mixed",
        help="Target quantization preset (q3-mixed recommended for 64 GB Macs)",
    )
    parser.add_argument("--expert-bits", type=int, default=3)
    parser.add_argument("--expert-group-size", type=int, default=64)
    parser.add_argument("--non-expert-bits", type=int, default=4)
    parser.add_argument("--non-expert-group-size", type=int, default=64)
    args = parser.parse_args()
    convert_checkpoint(
        src_dir=args.src,
        dst_dir=args.dst,
        mode=args.mode,
        expert_bits=args.expert_bits,
        expert_group_size=args.expert_group_size,
        non_expert_bits=args.non_expert_bits,
        non_expert_group_size=args.non_expert_group_size,
    )


if __name__ == "__main__":
    main()
