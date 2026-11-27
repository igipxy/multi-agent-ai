"""Compare new corpus with v0.10c under the frozen v0.10c tokenizer."""
from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

from experiments.tinylm.src.tokenizer import load_tokenizer
from .acquire import atomic_json, sha256

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "datasets/local-v10c-tatoeba-fullbase-20261019"
NEW = ROOT / "datasets/local-v10d-azab-clean-v2-20261019"


def rows(folder: Path, split: str):
    with (folder / f"{split}.jsonl").open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def audit(old: Path = OLD, new: Path = NEW) -> dict:
    old_manifest = json.loads((old / "manifest.json").read_text(encoding="utf-8"))
    new_manifest = json.loads((new / "manifest.json").read_text(encoding="utf-8"))
    tokenizer = load_tokenizer(old / "tokenizer.json", 8192, old_manifest["tokenizer_sha256"])
    candidate_tokenizer = load_tokenizer(new / "tokenizer.json", 8192, new_manifest["tokenizer_sha256"])
    by_split = {}
    genre_tokens = Counter()
    language_tokens = Counter()
    new_token_total = 0
    accepted_docs = 0
    candidate_narrative_tokens = 0
    narrative_characters = 0
    narrative_words = 0
    sample = []
    narrative_sequence_lengths = []
    for split in ("train", "validation", "test"):
        old_rows = list(rows(old, split))
        new_rows = list(rows(new, split))
        old_map = {item["document_id"]: item["text_sha256"] for item in old_rows}
        new_map = {item["document_id"]: item["text_sha256"] for item in new_rows}
        if any(new_map.get(key) != digest for key, digest in old_map.items()):
            raise ValueError(f"v0.10c {split} document missing or modified")
        added = [item for item in new_rows if item["document_id"] not in old_map]
        if any(item["group_id"] in old_manifest["split_group_ids"][partition]
               for item in added for partition in ("train", "validation", "test")):
            raise ValueError("New work overlaps a frozen old split group")
        by_split[split] = {"prior_documents": len(old_rows), "added_documents": len(added),
                           "added_ids": [item["document_id"] for item in added]}
        if split == "train":
            for row in new_rows:
                count = len(tokenizer.encode(row["text"]).ids) + 1  # EOD per packed document
                genre_tokens[row["genre"]] += count
                language_tokens[row["language"]] += count
                if row in added:
                    new_token_total += count
                    candidate_narrative_tokens += len(candidate_tokenizer.encode(row["text"]).ids) + 1
                    narrative_characters += len(row["text"])
                    narrative_words += len(row["text"].split())
                    narrative_sequence_lengths.extend(len(tokenizer.encode(paragraph).ids)
                        for paragraph in row["text"].split("\n\n") if paragraph.strip())
                    accepted_docs += 1
                    if len(sample) < 2: sample.append(row["text"][:500])
    baseline_tokens = old_manifest["unique_train_tokens"]
    # Corpus builder uses a freshly trained tokenizer, so its packed token count
    # is not directly comparable to v0.10c. This count is comparable.
    frozen_total = sum(language_tokens.values())
    spot_words = ["membacakan", "berjalan", "menyampaikan", "Mariamin", "Sipirok",
                  '"Halo," katanya.', "Café 🌿"]
    report = {"old_manifest_sha256": sha256(old / "manifest.json"),
              "new_manifest_sha256": sha256(new / "manifest.json"),
              "old_tokenizer_sha256": old_manifest["tokenizer_sha256"],
              "new_candidate_tokenizer_sha256": new_manifest["tokenizer_sha256"],
              "old_reported_train_tokens": baseline_tokens,
              "v10d_train_tokens_under_frozen_v10c_tokenizer": frozen_total,
              "frozen_tokenizer_delta": frozen_total - baseline_tokens,
              "added_train_tokens_under_frozen_v10c_tokenizer": new_token_total,
              "new_corpus_candidate_tokenizer_train_tokens": new_manifest["unique_train_tokens"],
              "added_train_documents": accepted_docs, "split_comparison": by_split,
              "narrative_tokenizer_comparison": {
                  "v10c_tokens": new_token_total, "v10d_candidate_tokens": candidate_narrative_tokens,
                  "v10c_tokens_per_word": new_token_total / narrative_words,
                  "v10d_tokens_per_word": candidate_narrative_tokens / narrative_words,
                  "v10c_tokens_per_character": new_token_total / narrative_characters,
                  "v10d_tokens_per_character": candidate_narrative_tokens / narrative_characters,
                  "characters": narrative_characters, "words": narrative_words},
              "indonesian_spot_token_counts": {word: {"v10c": len(tokenizer.encode(word).ids),
                  "v10d_candidate": len(candidate_tokenizer.encode(word).ids),
                  "roundtrip_v10c": tokenizer.decode(tokenizer.encode(word).ids) == word,
                  "roundtrip_v10d": candidate_tokenizer.decode(candidate_tokenizer.encode(word).ids) == word}
                  for word in spot_words},
              "narrative_paragraph_sequence_tokens_v10c": {
                  "count": len(narrative_sequence_lengths),
                  "median": statistics.median(narrative_sequence_lengths),
                  "p95": sorted(narrative_sequence_lengths)[int(.95 * (len(narrative_sequence_lengths) - 1))]},
              "train_language_tokens": dict(language_tokens), "train_genre_tokens": dict(genre_tokens),
              "manual_review_samples": sample,
              "vocab_size": new_manifest["vocab_size"]}
    return report


if __name__ == "__main__":
    result = audit()
    atomic_json(Path(__file__).with_name("v10d-audit-20261019.json"), result)
    print(json.dumps({k: v for k, v in result.items() if k != "manual_review_samples"}, indent=2))
