"""Opt-in bounded DailyDialog subset, preserving conversation-level source splits."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

from .tokenizer import file_sha256
from .audit_dialogue import shingles
from .utils import ROOT, atomic_json

REVISION = "5214b2a"
MAX_DOWNLOAD = 2_600_000
MAX_UNCOMPRESSED = 12_000_000
LIMITS = {"train": 600, "validation": 100, "test": 100}


def source_dialogues(path: Path):
    with zipfile.ZipFile(path) as archive:
        candidates = [name for name in archive.namelist()
                      if "dialogues" in name.lower() and "act" not in name.lower()
                      and "emotion" not in name.lower()]
        if len(candidates) != 1:
            raise ValueError("Expected exactly one dialogue text file in archive")
        info = archive.getinfo(candidates[0])
        if info.file_size > MAX_UNCOMPRESSED:
            raise ValueError("Uncompressed dialogue text exceeds cap")
        with io.TextIOWrapper(archive.open(info), encoding="utf-8") as handle:
            for line in handle:
                turns = [text.strip() for text in line.split("__eou__") if text.strip()]
                if len(turns) >= 2:
                    yield turns


def fetch(split: str, download: bool) -> tuple[Path, str]:
    url = f"https://huggingface.co/datasets/roskoN/dailydialog/resolve/{REVISION}/{split}.zip"
    path = ROOT / "data" / "raw" / f"dailydialog_{split}_{REVISION}.zip"
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}; use --download after reviewing CC BY-NC-SA 4.0 terms")
        with urlopen(Request(url, headers={"User-Agent": "UltralocalTinyLM/0.2 bounded research"}), timeout=30) as response:
            blob = response.read(MAX_DOWNLOAD + 1)
        if len(blob) > MAX_DOWNLOAD:
            raise ValueError("DailyDialog source exceeded bounded download")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
    if path.stat().st_size > MAX_DOWNLOAD:
        raise ValueError("Local DailyDialog archive exceeded cap")
    return path, url


def prepare(output: Path, *, download: bool = False, seed: int = 2026) -> Path:
    if output.exists():
        raise FileExistsError(output)
    samples = {}
    provenance = {}
    fingerprints: set[str] = set()
    seen_shingles: list[set[tuple[str, ...]]] = []
    near_duplicates_removed = 0
    for split, limit in LIMITS.items():
        path, url = fetch(split, download)
        dialogues = list(source_dialogues(path))
        random.Random(seed).shuffle(dialogues)
        selected = []
        for turns in dialogues:
            canonical = re.sub(r"\s+", " ", " ".join(turns)).casefold()
            digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if digest in fingerprints:
                continue
            # Restrict to short exchange pairs; first pair retains clear speaker order.
            user, assistant = turns[0], turns[1]
            if len(user) > 240 or len(assistant) > 240:
                continue
            row = {"user": user, "assistant": assistant, "language": "en",
                   "source": "DailyDialog", "license": "CC BY-NC-SA 4.0",
                   "conversation_sha256": digest}
            grams = shingles(row)
            if grams and any(other and min(len(grams), len(other)) / max(len(grams), len(other)) >= 0.8
                             and len(grams & other) / len(grams | other) >= 0.8
                             for other in seen_shingles):
                near_duplicates_removed += 1
                continue
            fingerprints.add(digest)
            seen_shingles.append(grams)
            selected.append(row)
            if len(selected) == limit:
                break
        if len(selected) < limit:
            raise ValueError(f"Only {len(selected)} usable {split} conversations; expected {limit}")
        samples[split] = selected
        provenance[split] = {"url": url, "archive_sha256": file_sha256(path),
                             "archive_bytes": path.stat().st_size, "selected_conversations": len(selected)}
    output.mkdir(parents=True)
    files = {}
    for split, rows in samples.items():
        path = output / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        files[split] = {"path": path.name, "sha256": file_sha256(path), "rows": len(rows)}
    manifest = {"source": "DailyDialog human-written conversations", "revision": REVISION,
                "source_page": "https://huggingface.co/datasets/roskoN/dailydialog",
                "paper": "https://aclanthology.org/I17-1099/",
                "license": "CC BY-NC-SA 4.0; noncommercial and share-alike restrictions apply",
                "split_method": "original conversation-level train/validation/test partitions, seeded subset selection, normalized exact and word-trigram Jaccard >=0.8 near-duplicate exclusion",
                "near_duplicates_removed": near_duplicates_removed,
                "limitations": "English only; first adjacent exchange per conversation; word-trigram filtering misses semantic paraphrases",
                "provenance": provenance, "files": files, "seed": seed}
    atomic_json(output / "manifest.json", manifest)
    return output / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    result = prepare(args.output.resolve(), download=args.download)
    print(result)


if __name__ == "__main__":
    main()
