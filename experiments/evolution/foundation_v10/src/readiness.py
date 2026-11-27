"""Freeze a larger bilingual evaluation protocol and compare tokenizer costs.

Only validation text is encoded for the tokenizer comparison. Test text is sealed:
its packed file is hashed and counted, never decoded or displayed here.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections import defaultdict
from pathlib import Path

from experiments.tinylm.src.tokenizer import file_sha256, load_tokenizer, roundtrip
from .corpus import verify


def tokenizer_statistics(corpus: Path, tokenizers: dict[str, Path], *, limit: int = 200) -> dict:
    manifest = verify(corpus / "manifest.json")
    if limit < 1:
        raise ValueError("Document limit must be positive")
    loaded = {name: load_tokenizer(path, 8192, file_sha256(path))
              for name, path in tokenizers.items()}
    stats: dict[str, dict] = defaultdict(dict)
    rows = [json.loads(line) for line in (corpus / "validation.jsonl").read_text(encoding="utf-8").splitlines()]
    for language in ("en", "id"):
        for genre in sorted({row["genre"] for row in rows if row["language"] == language}):
            texts = [row["text"] for row in rows if row["language"] == language and row["genre"] == genre][:limit]
            if not texts:
                continue
            chars = sum(len(text) for text in texts)
            words = sum(len(re.findall(r"\w+", text)) for text in texts)
            for name, tokenizer in loaded.items():
                tokens = sum(len(tokenizer.encode(text).ids) for text in texts)
                stats[name][f"{language}:{genre}"] = {
                    "documents": len(texts), "characters": chars, "words": words,
                    "tokens": tokens, "tokens_per_character": tokens / chars,
                    "tokens_per_word": tokens / words,
                }
    samples = ("Hello, apa kabar? 🌿", "  Rina's bag — tas biru!\n", "")
    for name, tokenizer in loaded.items():
        stats[name]["roundtrip"] = all(roundtrip(tokenizer, sample) == sample for sample in samples)
        stats[name]["sha256"] = file_sha256(tokenizers[name])
        stats[name]["vocab_size"] = tokenizer.get_vocab_size()
    return {"corpus_manifest_sha256": file_sha256(corpus / "manifest.json"),
            "corpus_tokenizer_sha256": manifest["tokenizer_sha256"],
            "tokenizers": dict(stats)}


def freeze_evaluation(corpus: Path, output: Path, *, validation_tokens: int = 40_000,
                      confirmation_tokens: int = 30_000) -> dict:
    """Reference disjoint existing document-group splits; never expose test content."""
    if output.exists():
        raise FileExistsError(output)
    manifest = verify(corpus / "manifest.json")
    if validation_tokens < 20_000 or confirmation_tokens < 20_000:
        raise ValueError("Evaluation slices must each contain at least 20,000 tokens per language")
    tracks = {}
    for language in ("en", "id"):
        for role, partition, count in (("selection", "validation", validation_tokens),
                                       ("confirmation", "test", confirmation_tokens)):
            name = f"{partition}_{language}.bin"
            path = corpus / name
            if not path.is_file() or path.stat().st_size // 2 < count:
                raise ValueError(f"Insufficient {partition} tokens for {language}")
            tracks[f"{role}_{language}"] = {
                "packed_file": name, "packed_sha256": file_sha256(path),
                "offset_tokens": 0, "tokens": count,
                "document_split_sha256": manifest["split_jsonl_sha256"][partition],
            }
    genre_tracks = {}
    tokenizer = load_tokenizer(corpus / "tokenizer.json", 8192, manifest["tokenizer_sha256"]) if (corpus / "tokenizer.json").exists() else None
    for partition in ("validation", "test"):
        source = corpus / f"{partition}.jsonl"
        if source.exists() and tokenizer is not None:
            counts: Counter[str] = Counter()
            document_hashes: dict[str, list[str]] = defaultdict(list)
            with source.open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    key = f"{row['language']}:{row['genre']}"
                    counts[f"{key}:documents"] += 1
                    counts[f"{key}:tokens"] += len(tokenizer.encode(row["text"]).ids)
                    document_hashes[key].append(row["text_sha256"])
            genre_tracks[partition] = {"counts": dict(counts),
                                       "document_hashes": dict(document_hashes)}
    frozen = {
        "corpus_manifest_sha256": file_sha256(corpus / "manifest.json"),
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "policy": "Select on validation only. Keep test sealed until one model and protocol are fixed.",
        "tracks": tracks,
        "genre_tracks": genre_tracks,
        "generation_prompts": {"en": ["One morning,", "The child opened the door and"],
                               "id": ["Pada suatu pagi,", "Anak itu membuka pintu dan"]},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.name + ".pending")
    pending.write_text(json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8")
    pending.replace(output)
    return frozen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("compare", "freeze"))
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--baseline-tokenizer", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "freeze":
        print(json.dumps(freeze_evaluation(args.corpus, args.output), indent=2))
    else:
        if args.output.exists() or not args.baseline_tokenizer:
            raise ValueError("Comparison output must be new and a baseline tokenizer is required")
        result = tokenizer_statistics(args.corpus, {"baseline": args.baseline_tokenizer,
                                                    "candidate": args.corpus / "tokenizer.json"})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
