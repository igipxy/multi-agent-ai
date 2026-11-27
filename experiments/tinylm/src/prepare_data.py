"""Bounded, provenance-aware document preparation and packed uint16 token files."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from .config import load_config
from .tokenizer import SPECIAL_TOKENS, file_sha256, train_tokenizer
from .utils import ROOT, atomic_json


ALICE_URL = "https://www.gutenberg.org/cache/epub/11/pg11.txt"
ALICE_MAX_BYTES = 300_000


def synthetic_documents(count: int, seed: int) -> list[str]:
    """Diverse deterministic text for tokenizer training and pipeline debugging."""
    if count < 10:
        raise ValueError("Synthetic corpus needs at least ten documents for three splits")
    rng = random.Random(seed)
    words = ("once upon a time little boy girl cat dog forest river found red blue green house "
             "morning night friend story walked looked said happy curious play the and was in "
             "pada suatu hari seekor kucing sedang berjalan di hutan melihat teman baru "
             "rumah buku makan minum anak kecil besar senang hujan matahari").split()
    marks = [".", ",", "!", "?", ";", " — ", "\n", " "]
    documents = []
    for index in range(count):
        pieces = [f"Story {index:04d}: "]
        for _ in range(70):
            pieces.append(rng.choice(words) + rng.choice(marks))
        pieces.append(" Lexicon " + " ".join(
            "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(4, 11)))
            for _ in range(50)))
        pieces.append(f" End {index:04d}.")
        documents.append("".join(pieces))
    return documents


def download_alice(destination: Path) -> dict:
    """Only this explicit command can fetch text; cap transfer below 300 kB."""
    if destination.exists():
        return {"url": ALICE_URL, "sha256": file_sha256(destination),
                "bytes": destination.stat().st_size, "downloaded_now": False}
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(ALICE_URL, headers={"User-Agent": "UltralocalTinyLM/0.1 (bounded research download)"})
    with urlopen(request, timeout=30) as response:
        data = response.read(ALICE_MAX_BYTES + 1)
    if len(data) > ALICE_MAX_BYTES:
        raise ValueError("Alice text exceeds the 300 kB download bound")
    data.decode("utf-8")
    destination.write_bytes(data)
    return {"url": ALICE_URL, "sha256": file_sha256(destination),
            "bytes": len(data), "downloaded_now": True}


def alice_chapters(text: str) -> list[str]:
    start = re.search(r"\*\*\* START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    end = re.search(r"\*\*\* END OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    if not start or not end or end.start() <= start.end():
        raise ValueError("Gutenberg start/end markers were not found; inspect source format")
    body = text[start.end():end.start()].replace("\r\n", "\n")
    chapters = re.split(r"(?m)^CHAPTER\s+[IVX]+\.\s*\n", body)
    chapters = [chapter.strip() for chapter in chapters if len(chapter.strip()) >= 1200]
    if len(chapters) != 12:
        raise ValueError(f"Expected 12 full Alice chapters, found {len(chapters)}")
    return chapters


def split_documents(documents: list[str], seed: int) -> dict[str, list[str]]:
    seen: set[str] = set()
    unique = []
    for document in documents:
        text = document.strip()
        if not text:
            raise ValueError("Empty document")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            unique.append(text)
    if len(unique) < 10:
        raise ValueError("Need at least ten unique documents for train/validation/test")
    random.Random(seed).shuffle(unique)
    n_test = max(1, round(len(unique) * 0.1))
    n_val = max(1, round(len(unique) * 0.1))
    return {"train": unique[:len(unique) - n_val - n_test],
            "validation": unique[len(unique) - n_val - n_test:-n_test],
            "test": unique[-n_test:]}


def pack_documents(documents: list[str], tokenizer, path: Path) -> dict:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite packed tokens: {path}")
    eod = tokenizer.token_to_id(SPECIAL_TOKENS[0])
    count = 0
    with path.open("wb") as handle:
        for document in documents:
            ids = tokenizer.encode(document, add_special_tokens=False).ids + [eod]
            np.asarray(ids, dtype="<u2").tofile(handle)
            count += len(ids)
    return {"path": path.name, "sha256": file_sha256(path),
            "tokens": count, "documents": len(documents), "bytes": path.stat().st_size}


def prepare(source: str, config_path: Path, output: Path, *, seed: int = 2026,
            synthetic_count: int = 600, download: bool = False) -> Path:
    _, model, _ = load_config(config_path)
    if output.exists():
        raise FileExistsError(f"Dataset version already exists: {output}")
    if source == "synthetic":
        documents = synthetic_documents(synthetic_count, seed)
        provenance = {"source": "deterministic local synthetic generator", "seed": seed,
                      "teacher_generated": False, "license": "project-generated test data"}
    elif source == "alice":
        raw = ROOT / "data" / "raw" / "alice_11.txt"
        if download:
            provenance = download_alice(raw)
        elif raw.is_file():
            provenance = {"url": ALICE_URL, "sha256": file_sha256(raw),
                          "bytes": raw.stat().st_size, "downloaded_now": False}
        else:
            raise FileNotFoundError("Alice text is absent; rerun with explicit --download")
        documents = alice_chapters(raw.read_text(encoding="utf-8"))
        provenance.update({"source": "Project Gutenberg eBook 11, Lewis Carroll",
                           "license": "Public domain in the USA (check jurisdiction)",
                           "teacher_generated": False, "source_page": "https://www.gutenberg.org/ebooks/11"})
    else:
        raise ValueError("Unknown source; TinyStories is intentionally excluded from the initial run")
    splits = split_documents(documents, seed)
    output.mkdir(parents=True)
    tokenizer_path = output / "tokenizer.json"
    tokenizer = train_tokenizer(splits["train"], tokenizer_path, model.vocab_size)
    packed = {name: pack_documents(docs, tokenizer, output / f"{name}.bin")
              for name, docs in splits.items()}
    manifest = {"source": source, "provenance": provenance,
                "config_path": str(config_path.resolve()), "config_sha256": file_sha256(config_path),
                "seed": seed, "split_method": "deduplicate exact normalized documents, seeded shuffle, 80/10/10 document split",
                "split_document_sha256": {name: [hashlib.sha256(doc.encode()).hexdigest() for doc in docs]
                                          for name, docs in splits.items()},
                "tokenizer_path": tokenizer_path.name,
                "tokenizer_sha256": file_sha256(tokenizer_path), "vocab_size": tokenizer.get_vocab_size(),
                "special_token_ids": {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS},
                "packed": packed}
    atomic_json(output / "manifest.json", manifest)
    return output / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("synthetic", "alice"), required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "tiny_1m.yaml")
    parser.add_argument("--output", type=Path, required=True, help="New versioned processed-data directory")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--synthetic-count", type=int, default=600)
    parser.add_argument("--download", action="store_true", help="Fetch at most 300 kB of Alice text")
    args = parser.parse_args()
    manifest = prepare(args.source, args.config.resolve(), args.output.resolve(),
                       seed=args.seed, synthetic_count=args.synthetic_count, download=args.download)
    print(manifest)
    print(json.dumps(json.loads(manifest.read_text(encoding="utf-8"))["packed"], indent=2))


if __name__ == "__main__":
    main()
