"""Stream train documents for genre balance and visible extraction defects."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from experiments.tinylm.src.tokenizer import file_sha256, load_tokenizer
from .corpus import verify


def audit(corpus: Path) -> dict:
    manifest = verify(corpus / "manifest.json")
    tokenizer = load_tokenizer(corpus / "tokenizer.json", 8192, manifest["tokenizer_sha256"])
    counts: Counter[str] = Counter()
    flags_by_source: Counter[str] = Counter()
    seen: set[str] = set()
    examples: dict[str, list[dict]] = {}
    with (corpus / "train.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = f"{row['language']}:{row['genre']}"
            text = row["text"]
            counts[f"{key}:documents"] += 1
            counts[f"{key}:tokens"] += len(tokenizer.encode(text).ids)
            counts[f"{key}:characters"] += len(text)
            if re.search(r"<\/?[a-z][^>]*>", text, re.I):
                counts["possible_html_markup"] += 1
                flags_by_source[f"{row['source_id']}:possible_html_markup"] += 1
            if "()" in text:
                counts["empty_parentheses"] += 1
                flags_by_source[f"{row['source_id']}:empty_parentheses"] += 1
            lines = [part.strip() for part in text.splitlines() if len(part.strip()) > 30]
            if lines and len(lines) - len(set(lines)) > max(2, len(lines) // 4):
                counts["repetitive_lines"] += 1
                flags_by_source[f"{row['source_id']}:repetitive_lines"] += 1
            if row["normalized_sha256"] in seen:
                raise ValueError("Exact duplicate in accepted training split")
            seen.add(row["normalized_sha256"])
            sample = examples.setdefault(key, [])
            if len(sample) < 3:
                sample.append({"document_id": row["document_id"], "url": row["url"],
                               "preview": text[:240]})
    train_tokens = sum(value for key, value in counts.items() if key.endswith(":tokens"))
    return {"manifest_sha256": file_sha256(corpus / "manifest.json"),
            "train_split_sha256": manifest["split_jsonl_sha256"]["train"],
            "tokenizer_sha256": manifest["tokenizer_sha256"],
            "tokenizer_count_note": "Document encodings omit packed end-of-document separators; compare packed totals separately.",
            "genre_language_counts": dict(sorted(counts.items())),
            "quality_flags_by_source": dict(sorted(flags_by_source.items())),
            "genre_token_proportions": {key.removesuffix(":tokens"): value / train_tokens
                                        for key, value in counts.items() if key.endswith(":tokens")},
            "train_only_samples": examples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit(args.corpus)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"genre_token_proportions": result["genre_token_proportions"],
                      "quality_flags": {key: value for key, value in result["genre_language_counts"].items()
                                        if ":" not in key}}, indent=2))


if __name__ == "__main__":
    main()
