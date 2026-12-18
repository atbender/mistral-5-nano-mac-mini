"""Fetch the pinned model files and check all four source shard digests."""

import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download

repo = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
revision = "9cd610c3f4de49ebdaed5ca745acee74757713d6"
root = Path(__file__).resolve().parents[1]
shards = json.loads((root / "benchmarks/source-sha256.json").read_text())
target = root / "checkpoint"
snapshot_download(
    repo,
    revision=revision,
    local_dir=target,
    allow_patterns=[
        *shards,
        "params.json",
        "tekken.json",
        "README.md",
        "LICENSE.md",
        "consolidated.safetensors.index.json",
    ],
    max_workers=2,
)
for name, expected in shards.items():
    with (target / name).open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")
    print("Verified", name, flush=True)
