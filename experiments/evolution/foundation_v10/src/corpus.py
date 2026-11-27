"""Build an auditable, document-split bilingual corpus from explicitly licensed local files.

No network access occurs here. External additions must be documented JSONL rows and
registered in sources.json before they can enter training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Iterator

from experiments.tinylm.src.data import load_manifest
from experiments.tinylm.src.prepare_data import pack_documents
from experiments.tinylm.src.tokenizer import SPECIAL_TOKENS, file_sha256, load_tokenizer, roundtrip, train_tokenizer

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT.parents[2]
DEFAULT_MIRACL = LAB / "experiments/tinylm/data/raw/v03_miracl_20190201_20261012_c/documents.jsonl"
DEFAULT_BOOKS = LAB / "experiments/tinylm/data/raw"
BOOKS = {"alice_11.txt": 11, "aesop_21.txt": 21, "oz_55.txt": 55,
         "peter_rabbit_14838.txt": 14838}
EN_MARKERS = {"the", "and", "with", "from", "which", "that", "was", "were", "their"}
ID_MARKERS = {"yang", "dan", "dengan", "dari", "pada", "adalah", "untuk", "tidak", "sebagai"}


def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\x00", "")
    return re.sub(r"[ \t]+", " ", text).replace("\r\n", "\n").strip()


def encoding_problem(text: str) -> bool:
    """Detect decoding loss and control characters without rejecting questions."""
    return "\ufffd" in text or any(ord(char) < 32 and char not in "\n\t" for char in text)


def language_check(text: str, expected: str) -> bool:
    words = re.findall(r"[a-z]+", text.lower())
    if len(words) < 40:
        return False
    en = sum(word in EN_MARKERS for word in words)
    ind = sum(word in ID_MARKERS for word in words)
    return en >= ind if expected == "en" else ind >= en


def scrub_gutenberg(text: str) -> str:
    start = re.search(r"\*\*\*\s*START OF (?:THE |THIS )?PROJECT GUTENBERG EBOOK[^\n]*\*\*\*", text, re.I)
    end = re.search(r"\*\*\*\s*END OF (?:THE |THIS )?PROJECT GUTENBERG EBOOK", text, re.I)
    if not start or not end or end.start() <= start.end():
        raise ValueError("Gutenberg start/end marker missing or out of order")
    return normalize(text[start.end():end.start()])


def shingle_signature(text: str) -> tuple[int, set[int]]:
    words = re.findall(r"\w+", text.casefold())
    grams = {zlib.crc32(" ".join(words[i:i + 5]).encode("utf-8"))
             for i in range(max(0, len(words) - 4))}
    weights = [0] * 64
    for gram in grams:
        value = int.from_bytes(hashlib.blake2b(gram.to_bytes(4, "little"), digest_size=8).digest(), "little")
        for bit in range(64):
            weights[bit] += 1 if value & (1 << bit) else -1
    return sum(1 << bit for bit, weight in enumerate(weights) if weight >= 0), grams


def near_duplicate(a: set[int], b: set[int], threshold: float = .82) -> bool:
    if not a or not b or min(len(a), len(b)) / max(len(a), len(b)) < threshold:
        return False
    return len(a & b) / len(a | b) >= threshold


def deduplicate(rows: Iterator[dict]) -> tuple[list[dict], Counter]:
    accepted: list[dict] = []
    rejected: Counter = Counter()
    exact: set[str] = set()
    buckets: dict[tuple[str, int, int], list[int]] = defaultdict(list)
    shingles: list[set[int]] = []
    for row in rows:
        try:
            language, source, group = row["language"], row["source_id"], row["group_id"]
            text = normalize(row["text"])
            if language not in ("en", "id") or not source or not group:
                raise ValueError("invalid_metadata")
            if not 200 <= len(text) <= 100_000:
                raise ValueError("extreme_length")
            if len(re.findall(r"\w+", text)) < 40 or not language_check(text, language):
                raise ValueError("language_or_quality")
            if encoding_problem(text) or text.count("\n") > len(text) // 25:
                raise ValueError("encoding_or_format")
            digest = sha_text(re.sub(r"\s+", " ", text).casefold())
            if digest in exact:
                raise ValueError("exact_duplicate")
            signature, grams = shingle_signature(text)
            candidates = set()
            for band in range(8):
                candidates.update(buckets[(language, band, (signature >> (band * 8)) & 255)])
            if any((signature ^ accepted[index]["simhash"]).bit_count() <= 8 and
                   near_duplicate(grams, shingles[index]) for index in candidates):
                raise ValueError("near_duplicate")
            row = {key: value for key, value in row.items() if key != "text"}
            row.update(text=text, text_sha256=sha_text(text), normalized_sha256=digest,
                       simhash=signature)
            index = len(accepted)
            accepted.append(row)
            shingles.append(grams)
            exact.add(digest)
            for band in range(8):
                buckets[(language, band, (signature >> (band * 8)) & 255)].append(index)
        except (KeyError, ValueError) as error:
            rejected[str(error)] += 1
    return accepted, rejected


def source_rows(miracl: Path, books_dir: Path,
                extra: Path | Iterable[Path] | None = None) -> Iterator[dict]:
    if not miracl.is_file():
        raise FileNotFoundError(miracl)
    with miracl.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            yield {"language": item["language"], "source_id": "miracl_2019_wikipedia",
                   "group_id": item.get("qid") or f"wiki:{item['language']}:{item['pageid']}",
                   "document_id": f"wiki:{item['language']}:{item['pageid']}",
                   "url": item["source_url"], "genre": "encyclopedia", "text": item["text"]}
    for filename, ebook in BOOKS.items():
        path = books_dir / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        text = scrub_gutenberg(path.read_text(encoding="utf-8-sig"))
        # Each book stays a single split group; paragraph chunks avoid huge documents.
        paragraphs = re.split(r"\n\s*\n", text)
        batch, number = [], 0
        for paragraph in paragraphs:
            batch.append(paragraph)
            if sum(map(len, batch)) >= 4000:
                number += 1
                yield {"language": "en", "source_id": "gutenberg_english",
                       "group_id": f"gutenberg:{ebook}", "document_id": f"gutenberg:{ebook}:{number}",
                       "url": f"https://www.gutenberg.org/ebooks/{ebook}", "genre": "narrative",
                       "text": "\n\n".join(batch)}
                batch = []
        if batch and sum(map(len, batch)) >= 200:
            number += 1
            yield {"language": "en", "source_id": "gutenberg_english",
                   "group_id": f"gutenberg:{ebook}", "document_id": f"gutenberg:{ebook}:{number}",
                   "url": f"https://www.gutenberg.org/ebooks/{ebook}", "genre": "narrative",
                   "text": "\n\n".join(batch)}
    extras = [extra] if isinstance(extra, Path) else list(extra or [])
    for extra_path in extras:
        with extra_path.open(encoding="utf-8") as handle:
            for line in handle:
                yield json.loads(line)


def split_groups(rows: list[dict], seed: int, *, holdout_narrative_books: bool = False) -> dict[str, list[dict]]:
    result = {split: [] for split in ("train", "validation", "test")}
    overrides: dict[str, str] = {}
    if holdout_narrative_books:
        lengths: Counter[str] = Counter()
        for row in rows:
            if row["source_id"] == "gutenberg_english":
                lengths[row["group_id"]] += len(row["text"])
        if len(lengths) < 3:
            raise ValueError("At least three independent books are needed for narrative holdout")
        held_out = sorted(lengths, key=lambda group: (-lengths[group], sha_text(f"{seed}:{group}")))[:2]
        overrides = {group: partition for group, partition in zip(held_out, ("validation", "test"))}
    for row in rows:
        key = f"{seed}:{row['group_id']}"
        value = int(sha_text(key)[:8], 16) % 20
        partition = overrides.get(row["group_id"])
        if partition is None and holdout_narrative_books and row["source_id"] == "gutenberg_english":
            partition = "train"
        result[partition or ("train" if value < 16 else "validation" if value < 18 else "test")].append(row)
    for language in ("en", "id"):
        if any(not any(row["language"] == language for row in part) for part in result.values()):
            raise ValueError(f"Insufficient {language} documents for all splits")
    return result


def validate_sources(path: Path, used: set[str]) -> dict:
    sources = json.loads(path.read_text(encoding="utf-8"))
    required = {"url", "snapshot", "dataset_license", "underlying_text_license",
                "provenance", "human_authorship", "redistribution_note"}
    for source in used:
        if source not in sources or not required.issubset(sources[source]) or any(
                not sources[source][field] for field in required):
            raise ValueError(f"Incomplete provenance/license manifest: {source}")
    return {source: sources[source] for source in sorted(used)}


def prepare(output: Path, *, miracl: Path = DEFAULT_MIRACL, books_dir: Path = DEFAULT_BOOKS,
            extra: Path | Iterable[Path] | None = None, source_registry: Path | None = None,
            seed: int = 1010,
            holdout_narrative_books: bool = False) -> Path:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    extras = [extra] if isinstance(extra, Path) else list(extra or [])
    rows, rejected = deduplicate(source_rows(miracl, books_dir, extras))
    source_registry = source_registry or ROOT / "configs/sources.json"
    sources = validate_sources(source_registry, {row["source_id"] for row in rows})
    splits = split_groups(rows, seed, holdout_narrative_books=holdout_narrative_books)
    for split, part in splits.items():
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in part:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tokenizer_path = output / "tokenizer.json"
    tokenizer = train_tokenizer((row["text"] for row in splits["train"]), tokenizer_path, 8192)
    packed = {}
    for split, part in splits.items():
        packed[split] = pack_documents([row["text"] for row in part], tokenizer, output / f"{split}.bin")
        for language in ("en", "id"):
            packed[f"{split}_{language}"] = pack_documents(
                [row["text"] for row in part if row["language"] == language],
                tokenizer, output / f"{split}_{language}.bin")
    samples = {"en": "The child carried a red bag to school. Café ☕",
               "id": "Anak itu membawa tas merah ke sekolah. Selamat pagi! 🌿"}
    if any(roundtrip(tokenizer, sample) != sample for sample in samples.values()):
        raise AssertionError("Unicode round trip failed")
    stats = {split: {language: {"documents": sum(row["language"] == language for row in part),
                                "characters": sum(len(row["text"]) for row in part if row["language"] == language),
                                "tokens": packed[f"{split}_{language}"]["tokens"]}
                     for language in ("en", "id")} for split, part in splits.items()}
    train_tokens = sum(stats["train"][lang]["tokens"] for lang in ("en", "id"))
    try:
        source_registry_path = source_registry.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        raise ValueError("Source registry must stay inside the versioned foundation_v10 directory")
    manifest = {"id": output.name, "seed": seed, "source": "v10_local_bilingual_plus_narrative",
                "source_registry_path": source_registry_path,
                "source_registry_sha256": file_sha256(source_registry),
                "sources": sources, "input_sha256": {"miracl": file_sha256(miracl),
                                                **{name: file_sha256(books_dir / name) for name in BOOKS},
                                                 **({"extra": file_sha256(extras[0])} if len(extras) == 1 else
                                                    {f"extra_{index}": file_sha256(path)
                                                     for index, path in enumerate(extras)})},
                "license": "Mixed source-specific terms; see embedded source registry records",
                "split_method": "whole document grouped by page QID or entire book, deterministic hash before tokenizer; global exact and shingle/SimHash near dedup",
                "holdout_narrative_books": holdout_narrative_books,
                "split_document_sha256": {split: [row["text_sha256"] for row in part] for split, part in splits.items()},
                "split_group_ids": {split: sorted({row["group_id"] for row in part}) for split, part in splits.items()},
                "split_jsonl_sha256": {split: file_sha256(output / f"{split}.jsonl") for split in splits},
                "rejections": dict(rejected), "source_counts": dict(Counter(row["source_id"] for row in rows)),
                "genre_counts": dict(Counter(row["genre"] for row in rows)),
                "language_stats": stats, "unique_train_tokens": train_tokens,
                "train_token_language_proportion": {language: stats["train"][language]["tokens"] / train_tokens for language in ("en", "id")},
                "tokenization_efficiency": {language: {"sample": sample,
                    "tokens_per_character": len(tokenizer.encode(sample).ids) / len(sample),
                    "tokens_per_word": len(tokenizer.encode(sample).ids) / len(sample.split()),
                    "roundtrip": roundtrip(tokenizer, sample) == sample} for language, sample in samples.items()},
                "vocab_size": tokenizer.get_vocab_size(), "tokenizer_path": tokenizer_path.name,
                "tokenizer_sha256": file_sha256(tokenizer_path),
                "special_token_ids": {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS},
                "packed": packed}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    load_manifest(output / "manifest.json", 8192)
    return output / "manifest.json"


def verify(path: Path) -> dict:
    manifest = load_manifest(path, 8192)
    load_tokenizer(path.parent / manifest["tokenizer_path"], 8192, manifest["tokenizer_sha256"])
    registry = ROOT / manifest.get("source_registry_path", "configs/sources.json")
    if not registry.is_relative_to(ROOT) or file_sha256(registry) != manifest["source_registry_sha256"]:
        raise ValueError("Source licensing record changed")
    groups = [set(manifest["split_group_ids"][split]) for split in ("train", "validation", "test")]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Source group crosses corpus splits")
    if any(file_sha256(path.parent / f"{split}.jsonl") != manifest["split_jsonl_sha256"][split]
           for split in ("train", "validation", "test")):
        raise ValueError("Frozen document split changed")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify"))
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/local-a")
    parser.add_argument("--extra", type=Path, nargs="+",
                        help="One or more licensed JSONL inputs; source_id values must be registered")
    parser.add_argument("--source-registry", type=Path,
                        help="Versioned source registry; defaults to configs/sources.json")
    parser.add_argument("--holdout-narrative-books", action="store_true")
    args = parser.parse_args()
    result = prepare(args.output, extra=args.extra, source_registry=args.source_registry,
                     holdout_narrative_books=args.holdout_narrative_books) if args.action == "prepare" else verify(args.output / "manifest.json")
    print(result if isinstance(result, Path) else json.dumps({"id": result["id"],
          "train_tokens": result["unique_train_tokens"], "tokenizer_sha256": result["tokenizer_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
