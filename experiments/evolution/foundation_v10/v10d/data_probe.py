"""Memory-mapped token reader check; no model training or checkpoint changes."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import psutil

from experiments.tinylm.src.data import load_manifest
from experiments.tinylm.src.tokenizer import load_tokenizer
from .acquire import atomic_json, sha256
from .audit import NEW


def run(corpus: Path = NEW) -> dict:
    manifest_path = corpus / "manifest.json"
    manifest = load_manifest(manifest_path, 8192)
    load_tokenizer(corpus / manifest["tokenizer_path"], 8192, manifest["tokenizer_sha256"])
    path = corpus / "train.bin"
    if path.stat().st_size % 2:
        raise ValueError("Packed uint16 file has odd byte length")
    tokens = np.memmap(path, dtype=np.uint16, mode="r")
    if len(tokens) < 256 or int(tokens.max()) >= 8192:
        raise ValueError("Packed token data incompatible with vocabulary")
    offsets = np.linspace(0, len(tokens) - 256, 100, dtype=int)
    begin = time.perf_counter()
    checksum = sum(int(tokens[index:index + 256].sum()) for index in offsets)
    seconds = time.perf_counter() - begin
    return {"corpus_manifest_sha256": sha256(manifest_path),
            "packed_sha256": sha256(path), "packed_tokens": len(tokens),
            "sampled_tokens": len(offsets) * 256, "checksum": checksum,
            "read_seconds": seconds, "sampled_tokens_per_second": round(25600 / seconds),
            "available_system_ram_bytes": psutil.virtual_memory().available,
            "peak_process_rss_bytes": psutil.Process().memory_info().rss,
            "checkpoint_compatibility": "New candidate tokenizer IDs differ from prior checkpoints; fresh weights required"}


if __name__ == "__main__":
    result = run()
    path = Path(__file__).with_name("data-probe-20261019.json")
    if path.exists(): raise FileExistsError(path)
    atomic_json(path, result)
    print(json.dumps(result, indent=2))
