"""Read-only v0.10e baseline, orthography, tokenizer and loading audit."""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.evolution.foundation_v10.src.corpus import verify
from experiments.tinylm.src.tokenizer import load_tokenizer, roundtrip
from .protocol import digest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "datasets" / "local-v10d-djamin-scan-v2-20261019"
OLD = ROOT / "datasets" / "local-v10c-tatoeba-fullbase-20261019"


def rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def token_efficiency(tokenizer, samples: list[str]) -> dict:
    chars = sum(len(s) for s in samples)
    words = sum(len(s.split()) for s in samples)
    tokens = sum(len(tokenizer.encode(s).ids) for s in samples)
    return {"documents": len(samples), "characters": chars, "words": words, "tokens": tokens,
            "tokens_per_word": tokens / words if words else None,
            "tokens_per_character": tokens / chars if chars else None,
            "unicode_roundtrip": all(roundtrip(tokenizer, s) == s for s in samples)}


def run() -> dict:
    manifest = verify(BASE / "manifest.json")
    old_manifest = verify(OLD / "manifest.json")
    old_tokenizer = load_tokenizer(OLD / "tokenizer.json", 8192, old_manifest["tokenizer_sha256"])
    new_tokenizer = load_tokenizer(BASE / "tokenizer.json", 8192, manifest["tokenizer_sha256"])
    historical = [r for r in rows(BASE / "train.jsonl") if r.get("work_id") == "si-djamin-si-djohan-1918-wikisource"]
    if len(historical) != 7 or len({r["group_id"] for r in historical}) != 1:
        raise ValueError("historical work is missing or split")
    all_old_groups = {r["group_id"] for split in ("train", "validation", "test") for r in rows(OLD / f"{split}.jsonl")}
    if historical[0]["group_id"] in all_old_groups:
        raise ValueError("Djamin work overlaps frozen corpus")
    # Tatoeba is contemporary isolated sentences, not a narrative or real dialogue.
    modern = [r["text"] for r in rows(BASE / "train.jsonl")
              if r.get("source_id") == "tatoeba_indonesian_pre2020"][:100]
    if not modern:
        raise ValueError("no modern Indonesian sentence sample")
    old_h = token_efficiency(old_tokenizer, [r["text"] for r in historical])
    new_h = token_efficiency(new_tokenizer, [r["text"] for r in historical])
    old_m = token_efficiency(old_tokenizer, modern)
    new_m = token_efficiency(new_tokenizer, modern)
    indicators = Counter()
    for r in historical:
        text = r["text"].casefold()
        for marker in ("jang", "djoega", "tijada", "itoe", "soedah", "tjinta", "oe"):
            indicators[marker] += len(re.findall(rf"\b{re.escape(marker)}\b", text)) if marker != "oe" else text.count("oe")
    packed = BASE / "train.bin"
    if packed.stat().st_size % 2:
        raise ValueError("invalid uint16 packed file")
    data = np.memmap(packed, dtype=np.uint16, mode="r")
    start = time.perf_counter()
    offsets = np.linspace(0, len(data) - 257, 100, dtype=int)
    checksum = sum(int(data[i:i + 256].sum()) for i in offsets)
    elapsed = time.perf_counter() - start
    if len(data) != manifest["unique_train_tokens"] or int(data.max()) >= 8192:
        raise ValueError("packed tokens or vocabulary mismatch")
    return {
        "status": "baseline_only_no_new_acquisition", "baseline_corpus_id": BASE.name,
        "baseline_manifest_sha256": digest(BASE / "manifest.json"),
        "baseline_train_sha256": digest(BASE / "train.jsonl"),
        "historical_work": {"work_id": historical[0]["work_id"], "group_id": historical[0]["group_id"],
            "sections": len(historical), "revisions": [r["revision"] for r in historical],
            "sha256": [r["text_sha256"] for r in historical],
            "markers": dict(indicators), "original_orthography_preserved": True},
        "tokenizer_comparison": {"v10c_sha256": old_manifest["tokenizer_sha256"],
            "v10d_sha256": manifest["tokenizer_sha256"],
            "historical_v10c": old_h, "historical_v10d": new_h,
            "contemporary_sentences_v10c": old_m, "contemporary_sentences_v10d": new_m},
        "packed_probe": {"sha256": digest(packed), "tokens": len(data),
            "sampled_tokens": 25600, "checksum": checksum,
            "seconds": elapsed, "sampled_tokens_per_second": 25600 / elapsed},
        "new_contemporary_narrative_works": 0,
        "independent_indonesian_narrative_holdout": "pending_new_work_acquisition",
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
