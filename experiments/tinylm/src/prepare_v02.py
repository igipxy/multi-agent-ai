"""Prepare a bounded human-authored corpus with the v0.1 tokenizer unchanged.

All network access is opt-in via --download. Entire books, not adjacent
paragraphs, are assigned to splits to avoid within-work leakage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

from .data import load_manifest
from .prepare_data import pack_documents
from .tokenizer import SPECIAL_TOKENS, file_sha256, load_tokenizer
from .utils import ROOT, atomic_json

SOURCES = (
    ("alice", 11, "train", "Lewis Carroll", "alice_11.txt"),
    ("oz", 55, "train", "L. Frank Baum", "oz_55.txt"),
    ("aesop", 21, "validation", "Aesop; George Fyler Townsend", "aesop_21.txt"),
    ("peter_rabbit", 14838, "test", "Beatrix Potter", "peter_rabbit_14838.txt"),
)
MAX_SOURCE_BYTES = 650_000


def body(text: str) -> str:
    start = re.search(r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.I | re.S)
    end = re.search(r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.I | re.S)
    if not start or not end or end.start() <= start.end():
        raise ValueError("Project Gutenberg body markers are missing")
    content = text[start.end():end.start()].replace("\r\n", "\n").strip()
    if len(content) < 2000:
        raise ValueError("Source body is unexpectedly short")
    return content


def fetch(path: Path, ebook: int, download: bool) -> dict:
    url = f"https://www.gutenberg.org/cache/epub/{ebook}/pg{ebook}.txt"
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}; use --download after reviewing sources")
        request = Request(url, headers={"User-Agent": "UltralocalTinyLM/0.2 bounded research corpus"})
        with urlopen(request, timeout=30) as response:
            data = response.read(MAX_SOURCE_BYTES + 1)
        if len(data) > MAX_SOURCE_BYTES:
            raise ValueError(f"Source {ebook} exceeds {MAX_SOURCE_BYTES} bytes")
        data.decode("utf-8-sig")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if path.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError(f"Local source {ebook} exceeds byte cap")
    return {"url": url, "source_page": f"https://www.gutenberg.org/ebooks/{ebook}",
            "sha256": file_sha256(path), "bytes": path.stat().st_size}


def prepare(output: Path, old_manifest_path: Path, *, download: bool = False) -> Path:
    if output.exists():
        raise FileExistsError(output)
    old = load_manifest(old_manifest_path, 4096)
    tokenizer_source = old_manifest_path.parent / old["tokenizer_path"]
    tokenizer = load_tokenizer(tokenizer_source, 4096, old["tokenizer_sha256"])
    split_docs: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    split_hashes: dict[str, list[str]] = {key: [] for key in split_docs}
    provenance = []
    normalized_hashes: set[str] = set()
    for label, ebook, split, author, filename in SOURCES:
        source = ROOT / "data" / "raw" / filename
        record = fetch(source, ebook, download)
        content = body(source.read_text(encoding="utf-8-sig"))
        normalized = re.sub(r"\s+", " ", content).casefold()
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if digest in normalized_hashes:
            raise ValueError(f"Duplicate work: {label}")
        normalized_hashes.add(digest)
        split_docs[split].append(content)
        split_hashes[split].append(hashlib.sha256(content.encode("utf-8")).hexdigest())
        provenance.append({"label": label, "author": author, "split": split,
                           "license": "Project Gutenberg lists public domain in the USA; local jurisdiction must be checked",
                           "human_authored": True, **record})
    output.mkdir(parents=True)
    shutil.copyfile(tokenizer_source, output / "tokenizer.json")
    if file_sha256(output / "tokenizer.json") != old["tokenizer_sha256"]:
        raise ValueError("Tokenizer changed during copy")
    packed = {key: pack_documents(docs, tokenizer, output / f"{key}.bin")
              for key, docs in split_docs.items()}
    manifest = {"source": "v02_gutenberg_books", "provenance": provenance,
                "split_method": "whole source books; no work appears in two splits; normalized SHA-256 exact duplicate check",
                "limitations": "Four works only; related Aesop fables can share motifs with other works; no Indonesian text yet.",
                "split_document_sha256": split_hashes,
                "tokenizer_path": "tokenizer.json", "tokenizer_sha256": old["tokenizer_sha256"],
                "vocab_size": tokenizer.get_vocab_size(),
                "special_token_ids": {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS},
                "packed": packed}
    atomic_json(output / "manifest.json", manifest)
    load_manifest(output / "manifest.json", 4096)
    return output / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--old-manifest", type=Path,
                        default=ROOT / "data" / "processed" / "alice-v1" / "manifest.json")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    result = prepare(args.output.resolve(), args.old_manifest.resolve(), download=args.download)
    print(json.dumps(json.loads(result.read_text(encoding="utf-8"))["packed"], indent=2))


if __name__ == "__main__":
    main()
