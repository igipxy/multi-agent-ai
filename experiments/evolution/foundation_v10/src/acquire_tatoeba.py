"""Acquire a bounded, attributed Indonesian Tatoeba sentence export.

Only Tatoeba's official per-language detailed export is accepted.  Rows are
grouped into documents by contributor and coarse genre; a contributor is the
split group so one person's style cannot leak across train/validation/test.
The adapter deliberately refuses other languages: parallel translations must
first gain translation-family grouping before bilingual import is safe.
"""
from __future__ import annotations

import argparse
import bz2
import hashlib
import io
import json
import re
import urllib.request
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from experiments.tinylm.src.tokenizer import file_sha256

EXPORT_URL = "https://downloads.tatoeba.org/exports/per_language/ind/ind_sentences_detailed.tsv.bz2"
LICENSE_URL = "https://creativecommons.org/licenses/by/2.0/fr/"
TERMS_URL = "https://en.wiki.tatoeba.org/articles/show/using-the-tatoeba-corpus"


def classify_genre(text: str) -> str:
    """Coarse, deterministic classes for diversity accounting, not semantics."""
    lowered = f" {text.casefold()} "
    conversational = ("?" in text or "!" in text or
                      any(token in lowered for token in (" saya ", " aku ", " kamu ", " anda ",
                                                          " kami ", " kita ", " tolong ", " halo ")))
    return "conversation" if conversational else "everyday_statement"


def parse_export(raw_bz2: bytes, *, cutoff: date, max_sentences: int) -> tuple[list[dict], Counter]:
    rejected: Counter = Counter()
    rows: list[dict] = []
    try:
        raw = bz2.decompress(raw_bz2)
    except OSError as error:
        raise ValueError("Tatoeba export is not valid bzip2") from error
    if len(raw) > 20_000_000:
        raise ValueError("Decompressed Tatoeba export exceeds 20 MB safety cap")
    with io.StringIO(raw.decode("utf-8")) as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 6:
                rejected["malformed"] += 1
                continue
            sentence_id, language, text, username, created, modified = fields
            if language != "ind":
                raise ValueError("Official Indonesian export contained another language")
            if not sentence_id.isdigit() or not username.strip():
                rejected["missing_attribution"] += 1
                continue
            try:
                created_date = date.fromisoformat(created[:10])
            except ValueError:
                rejected["invalid_date"] += 1
                continue
            if created_date > cutoff:
                rejected["after_human_authorship_cutoff"] += 1
                continue
            text = text.strip()
            if not 3 <= len(text) <= 500 or "\ufffd" in text or any(
                    ord(char) < 32 and char not in "\t\n" for char in text):
                rejected["text_quality"] += 1
                continue
            rows.append({"sentence_id": int(sentence_id), "text": text,
                         "username": username.strip(), "created": created,
                         "modified": modified, "genre": classify_genre(text)})
            if len(rows) >= max_sentences:
                break
    return rows, rejected


def build_documents(rows: list[dict], *, target_characters: int = 3000) -> list[dict]:
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        buckets[(row["username"], row["genre"])].append(row)
    documents = []
    for (username, genre), items in sorted(buckets.items()):
        batch: list[dict] = []
        batch_chars = 0
        part = 0
        for item in sorted(items, key=lambda value: value["sentence_id"]):
            if batch and batch_chars + len(item["text"]) > target_characters:
                part += 1
                documents.append(_document(username, genre, part, batch))
                batch, batch_chars = [], 0
            batch.append(item)
            batch_chars += len(item["text"]) + 1
        if batch:
            part += 1
            documents.append(_document(username, genre, part, batch))
    return documents


def _document(username: str, genre: str, part: int, rows: list[dict]) -> dict:
    ids = [row["sentence_id"] for row in rows]
    return {
        "language": "id", "source_id": "tatoeba_indonesian_pre2020",
        "group_id": f"tatoeba:contributor:{username}",
        "document_id": f"tatoeba:ind:{username}:{genre}:{part:04d}",
        "url": f"https://tatoeba.org/en/user/profile/{username}", "genre": genre,
        "text": "\n".join(row["text"] for row in rows),
        "work_rights": {
            "license": "CC BY 2.0 FR", "license_url": LICENSE_URL,
            "attribution": username, "sentence_ids": ids,
            "sentence_urls": [f"https://tatoeba.org/en/sentences/show/{value}" for value in ids],
            "changes": "Sentences concatenated into a training document; wording unchanged."
        }
    }


def acquire(output: Path, *, max_bytes: int = 2_000_000, max_sentences: int = 50_000,
            cutoff: date = date(2019, 12, 31), timeout: int = 30) -> dict:
    if output.exists() or output.with_suffix(".manifest.json").exists():
        raise FileExistsError(output)
    if not 100_000 <= max_bytes <= 10_000_000:
        raise ValueError("Compressed transfer cap must be 100 KB to 10 MB")
    if not 1 <= max_sentences <= 100_000 or not 1 <= timeout <= 120:
        raise ValueError("Invalid sentence or timeout bound")
    request = urllib.request.Request(EXPORT_URL,
        headers={"User-Agent": "Ultralocal-Evolution-v0.10c/1.0 research"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.url != EXPORT_URL:
            raise ValueError("Unexpected redirect outside the approved export URL")
        raw = response.read(max_bytes + 1)
        last_modified = response.headers.get("Last-Modified")
    if len(raw) > max_bytes:
        raise ValueError("Bounded download byte limit exceeded")
    rows, rejected = parse_export(raw, cutoff=cutoff, max_sentences=max_sentences)
    documents = build_documents(rows)
    if not documents:
        raise ValueError("No attributed pre-cutoff Indonesian sentences accepted")
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.name + ".pending")
    with pending.open("w", encoding="utf-8") as handle:
        for record in documents:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    pending.replace(output)
    authors = sorted({row["username"] for row in rows})
    manifest = {
        "id": output.stem, "source_id": "tatoeba_indonesian_pre2020",
        "source_url": EXPORT_URL, "terms_url": TERMS_URL,
        "license": "CC BY 2.0 FR", "license_url": LICENSE_URL,
        "snapshot_last_modified": last_modified,
        "human_authorship_cutoff": cutoff.isoformat(),
        "cutoff_reason": "Pre-2020 rows reduce, but cannot eliminate, synthetic or copied-text risk.",
        "rights_policy": "Only official exported rows with a named contributor are accepted; sentence IDs and attribution are retained per document.",
        "translation_leakage_policy": "Indonesian-only import; other languages are refused until translation-family split grouping exists.",
        "remote_bytes": len(raw), "compressed_sha256": hashlib.sha256(raw).hexdigest(),
        "accepted_sentences": len(rows), "accepted_documents": len(documents),
        "contributors": authors, "contributor_count": len(authors),
        "genre_counts": dict(Counter(row["genre"] for row in rows)),
        "rejections": dict(rejected), "output_sha256": file_sha256(output),
    }
    manifest_path = output.with_suffix(".manifest.json")
    pending_manifest = manifest_path.with_name(manifest_path.name + ".pending")
    pending_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    pending_manifest.replace(manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-bytes", type=int, default=2_000_000)
    parser.add_argument("--max-sentences", type=int, default=50_000)
    parser.add_argument("--cutoff", type=date.fromisoformat, default=date(2019, 12, 31))
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()
    print(json.dumps(acquire(args.output, max_bytes=args.max_bytes,
                             max_sentences=args.max_sentences, cutoff=args.cutoff,
                             timeout=args.timeout), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
