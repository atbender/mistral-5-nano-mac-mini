"""Produce a trunk-only safetensor plus bit-preserving, layer-major MXFP4 expert records."""

import json, mmap, sys, hashlib, time
from pathlib import Path

src, dst = map(Path, sys.argv[1:3])
dst.mkdir(exist_ok=True)
idx = {}
files = []
for p in sorted(src.glob("consolidated-*.safetensors")):
    f = p.open("rb")
    n = int.from_bytes(f.read(8), "little")
    h = json.loads(f.read(n))
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    files.append(m)
    for k, v in h.items():
        if k == "__metadata__":
            continue
        start, end = v["data_offsets"]
        idx[k] = (v, m, 8 + n + start, end - start)


def tensor(k):
    v, m, o, n = idx[k]
    return memoryview(m)[o : o + n]


def save(name, chunks):
    target = dst / name
    if target.exists() and Path(str(target) + ".sha").exists():
        return
    tmp = target.with_suffix(".part")
    sha = hashlib.sha256()
    with tmp.open("wb") as out:
        for chunk in chunks:
            out.write(chunk)
            sha.update(chunk)
    tmp.replace(target)
    Path(str(target) + ".sha").write_text(sha.hexdigest())
    print(name, target.stat().st_size, flush=True)


for name in ["params.json", "tekken.json", "LICENSE.md", "README.md"]:
    save(name, [(src / name).read_bytes()])
header = {}
offset = 0
layers = sorted(
    {int(k.split(".")[1]) for k in idx if k.startswith("layers.") and ".experts." in k}
)
assert len(layers) == 28
save("layers.json", [json.dumps(layers).encode()])
for k, (v, m, o, n) in idx.items():
    if (
        k.split(".")[0]
        in ("layers", "tok_embeddings", "output", "norm", "wide_residual_readout")
        and ".experts." not in k
    ):
        header[k] = dict(v, data_offsets=[offset, offset + n])
        offset += n


def trunk():
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    yield len(h).to_bytes(8, "little") + h
    for k in header:
        yield tensor(k)


def experts(layer):
    for i in range(512):
        for w in ("w1", "w2"):
            for suffix, size in [("weight", 1572864), ("weight_scale", 98304)]:
                x = tensor(f"layers.{layer}.experts.{i}.{w}.{suffix}")
                assert len(x) == size
                yield x


print(layers, offset, flush=True)
save("trunk.safetensors", trunk())
for i, l in enumerate(layers):
    save(f"expert-{i:02}.bin", experts(l))
