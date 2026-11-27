"""Rights-gated, work-family splits for a future contemporary narrative slice.

This module never fetches text or changes an existing corpus. Callers must
provide individually audited works; whole edition/translation families stay
together. Confirmation output is written only once, before model training.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from experiments.evolution.foundation_v10.src.corpus import near_duplicate, shingle_signature

SPLITS = ("train", "narrative_validation", "narrative_confirmation")
RIGHTS = ("work_id", "family_id", "title", "author", "source_url", "license",
          "rights_url", "attribution", "rights_reviewed", "language", "era")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def validate_record(row: dict) -> None:
    missing = [key for key in RIGHTS if not row.get(key)]
    if missing or row["rights_reviewed"] is not True:
        raise ValueError(f"incomplete work rights: {missing}")
    if row["language"] != "id" or row["era"] != "contemporary":
        raise ValueError("only rights-reviewed contemporary Indonesian works enter this protocol")
    if not row["source_url"].startswith("https://") or not row["rights_url"].startswith("https://"):
        raise ValueError("source and rights URLs must use HTTPS")
    if not isinstance(row.get("text"), str) or len(row["text"].strip()) < 100:
        raise ValueError("missing or too-short text")
    if "\ufffd" in row["text"] or "\x00" in row["text"]:
        raise ValueError("corrupt Unicode")


def check_overlap(rows: list[dict], frozen_rows: list[dict]) -> None:
    """Reject family, exact-text, and substantial near-text overlap."""
    old_families = {r.get("family_id", r.get("group_id")) for r in frozen_rows}
    old_texts = {normalized(r["text"]) for r in frozen_rows}
    old_grams = [shingle_signature(r["text"])[1] for r in frozen_rows]
    seen_families: dict[str, str] = {}
    seen_texts: set[str] = set()
    seen_grams: list[tuple[str, set[int]]] = []
    for row in rows:
        validate_record(row)
        family = row["family_id"]
        split = row["split"]
        if split not in SPLITS:
            raise ValueError("invalid split")
        if family in old_families:
            raise ValueError("work family overlaps existing corpus")
        if family in seen_families and seen_families[family] != split:
            raise ValueError("work family crosses new splits")
        seen_families[family] = split
        norm = normalized(row["text"])
        if norm in old_texts or norm in seen_texts:
            raise ValueError("exact text overlap")
        grams = shingle_signature(row["text"])[1]
        if any(near_duplicate(grams, other) for other in old_grams):
            raise ValueError("near overlap with existing corpus")
        if any(near_duplicate(grams, other) and other_family != family
               for other_family, other in seen_grams):
            raise ValueError("near overlap between work families")
        seen_texts.add(norm)
        seen_grams.append((family, grams))


def freeze(rows: list[dict], frozen_rows: list[dict], output: Path,
           tokenizer, tokenizer_sha256: str) -> dict:
    """Freeze versioned work partitions. Refuse overwrite or empty holdouts."""
    if output.exists():
        raise FileExistsError(output)
    check_overlap(rows, frozen_rows)
    families = {split: {r["family_id"] for r in rows if r["split"] == split} for split in SPLITS}
    if any(not families[split] for split in SPLITS):
        raise ValueError("independent train, validation, and confirmation works required")
    output.mkdir(parents=True)
    try:
        stats = {}
        for split in SPLITS:
            path = output / f"{split}.jsonl"
            subset = sorted((r for r in rows if r["split"] == split), key=lambda r: (r["family_id"], r["work_id"]))
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                for row in subset:
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            stats[split] = {"works": len(subset), "families": len(families[split]),
                            "tokens": sum(len(tokenizer.encode(r["text"]).ids) for r in subset),
                            "sha256": digest(path)}
        manifest = {"status": "frozen_before_training", "tokenizer_sha256": tokenizer_sha256,
                    "splits": stats, "family_ids": {k: sorted(v) for k, v in families.items()},
                    "source_record_count": len(rows)}
        temp = output / "manifest.json.pending"
        temp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, output / "manifest.json")
        return manifest
    except Exception:
        # Leave partial evidence visible for diagnosis; callers must choose a new output.
        raise


def verify_frozen(output: Path) -> dict:
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    families = [set(manifest["family_ids"][split]) for split in SPLITS]
    if any(families[i] & families[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("work family leakage")
    for split in SPLITS:
        path = output / f"{split}.jsonl"
        if digest(path) != manifest["splits"][split]["sha256"]:
            raise ValueError("frozen split changed")
        with path.open(encoding="utf-8") as stream:
            actual = {json.loads(line)["family_id"] for line in stream}
        if actual != families[SPLITS.index(split)]:
            raise ValueError("manifest and split families disagree")
    return manifest
