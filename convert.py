"""Run the upstream trunk converter with small shards, never materializing a routed layer."""

import sys, json, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
import mlx.core as mx
import convert_nemochonk as conv

p = argparse.ArgumentParser()
p.add_argument("--bits", type=int, choices=[4, 8, 16], default=4)
a = p.parse_args()
src = Path("raw")
assert (src / "trunk.safetensors").exists()
assert json.loads((src / "layers.json").read_text()) == [
    i - 1
    for i, ch in enumerate(
        json.loads((src / "params.json").read_text())["hybrid_layer_pattern"]
    )
    if ch == "E"
]
mx.set_cache_limit(128 << 20)
writer = conv.ShardWriter
conv.ShardWriter = lambda d: writer(d, max_shard_bytes=500_000_000)
if a.bits == 16:
    conv.convert_checkpoint(src, Path("bf16"), mode="mxfp4")
else:
    conv.convert_checkpoint(
        src, Path(f"q{a.bits}"), mode="mxfp4-q4", non_expert_bits=a.bits
    )
