"""Cross-check the repack against random source records without ML dependencies."""

from pathlib import Path
import json, random, sys, hashlib

src, dst = map(Path, sys.argv[1:])
original = {}


def index(p):
    f = p.open("rb")
    size = int.from_bytes(f.read(8), "little")
    header = json.loads(f.read(size))
    for k, v in header.items():
        if k == "__metadata__":
            continue
        lo, hi = v["data_offsets"]
        yield k, (f, 8 + size + lo, hi - lo)


def read(record):
    f, pos, n = record
    f.seek(pos)
    b = f.read(n)
    assert len(b) == n
    return b


for p in src.glob("consolidated-*.safetensors"):
    original.update(index(p))
layers = json.loads((dst / "layers.json").read_text())
params = json.loads((src / "params.json").read_text())
assert layers == [
    i - 1 for i, x in enumerate(params["hybrid_layer_pattern"]) if x == "E"
]
rng = random.Random(1234)
count = 0
for i, l in enumerate(layers):
    with (dst / f"expert-{i:02}.bin").open("rb") as f:
        for e in [0, 511, *rng.sample(range(1, 511), 3)]:
            f.seek(e * 3342336)
            for w in ["w1", "w2"]:
                for suffix in ["weight", "weight_scale"]:
                    name = f"layers.{l}.experts.{e}.{w}.{suffix}"
                    b = read(original[name])
                    assert f.read(len(b)) == b, (name, i)
            count += 1
print(
    "Checked",
    count,
    "complete random/boundary expert records across",
    len(layers),
    "layers",
)
dense = dict(index(dst / "trunk.safetensors"))
for k, record in dense.items():
    f, pos, n = record
    g, off, length = original[k]
    assert n == length
    f.seek(pos)
    g.seek(off)
    for j in range(0, n, 1 << 20):
        size = min(n - j, 1 << 20)
        assert f.read(size) == g.read(size), k
print("Matched", len(dense), "trunk tensors against the original shards")
