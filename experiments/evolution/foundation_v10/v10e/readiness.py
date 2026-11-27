"""Short CPU compatibility check on the existing packed corpus; no optimizer step."""
from __future__ import annotations

import gc
import json
import time
import argparse
from pathlib import Path

import numpy as np
import psutil
import torch

from experiments.tinylm.src.config import ModelConfig
from experiments.tinylm.src.model import TinyLM
from experiments.tinylm.src.tokenizer import load_tokenizer
from .audit import BASE
from .protocol import digest

CONFIGS = {
    "5m": dict(vocab_size=8192, n_layers=4, d_model=256, n_heads=4, d_ff=1024, context_length=256),
    "20m": dict(vocab_size=8192, n_layers=10, d_model=384, n_heads=6, d_ff=1536, context_length=256),
}


def run(corpus_dir: Path = BASE) -> dict:
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    load_tokenizer(corpus_dir / "tokenizer.json", 8192, manifest["tokenizer_sha256"])
    packed = np.memmap(corpus_dir / "train.bin", dtype=np.uint16, mode="r")
    if len(packed) != manifest["unique_train_tokens"] or int(packed[:1024].max()) >= 8192:
        raise ValueError("packed corpus/tokenizer mismatch")
    offsets = np.linspace(0, len(packed) - 257, 100, dtype=int)
    io_start = time.perf_counter()
    checksum = sum(int(packed[index:index + 256].sum()) for index in offsets)
    io_seconds = time.perf_counter() - io_start
    results = {}
    torch.set_num_threads(4)
    for name, dimensions in CONFIGS.items():
        available_before = psutil.virtual_memory().available
        if available_before < 1_500_000_000:
            results[name] = {"status": "skipped_low_available_ram", "available_bytes": available_before}
            continue
        start = time.perf_counter()
        model = TinyLM(ModelConfig(**dimensions)).cpu().eval()
        init_seconds = time.perf_counter() - start
        sample = torch.from_numpy(np.array(packed[:128], dtype=np.int64)).unsqueeze(0)
        with torch.no_grad():
            # Two warmed runs so this measures model compatibility, not training throughput.
            model(sample)
            begin = time.perf_counter()
            logits, _ = model(sample)
        forward_seconds = time.perf_counter() - begin
        if not torch.isfinite(logits).all() or logits.shape != (1, 128, 8192):
            raise ValueError("nonfinite or incorrect logits")
        results[name] = {"status": "cpu_forward_passed", "parameter_count": model.parameter_count,
                         "init_seconds": init_seconds, "second_forward_seconds": forward_seconds,
                         "input_tokens": 128, "process_rss_bytes": psutil.Process().memory_info().rss,
                         "available_system_ram_bytes": psutil.virtual_memory().available}
        del model, logits
        gc.collect()
    return {"corpus_id": corpus_dir.name, "manifest_sha256": digest(corpus_dir / "manifest.json"),
            "tokenizer_sha256": manifest["tokenizer_sha256"], "checks": results,
            "cached_mmap_probe": {"sampled_tokens": 25600, "checksum": checksum,
                                  "seconds": io_seconds,
                                  "sampled_tokens_per_second": 25600 / io_seconds},
            "training_started": False, "optimizer_steps": 0,
            "runtime_projection_basis": "Prior v0.10d three-step CPU optimizer probes; forward-only timings here must not be extrapolated as training throughput"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=BASE)
    args = parser.parse_args()
    print(json.dumps(run(args.corpus), indent=2))
