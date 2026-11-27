"""Fetch only a bounded English/Indonesian sample of MIRACL's 2019 Wikipedia corpus.

The upstream dataset is a passage corpus. Passages are regrouped by Wikipedia
article ID *before* document splitting, so related passages cannot cross splits.
Network access happens only when this command is run explicitly.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, quote
from urllib.request import Request, urlopen

from .prepare_v03 import near_duplicate
from .tokenizer import file_sha256
from .utils import atomic_json

DATASET = "miracl/miracl-corpus"
SNAPSHOT = "2019-02-01T00:00:00Z"
MAX_RESPONSE_BYTES = 1_000_000
MAX_TRANSFER_BYTES = 35_000_000


class BoundedReader:
    """Count compressed bytes and refuse a download beyond the stated cap."""

    def __init__(self, source, meter: list[int]) -> None:
        self.source = source
        self.meter = meter

    def read(self, size: int = -1) -> bytes:
        remaining = MAX_TRANSFER_BYTES - self.meter[0]
        if remaining <= 0:
            raise ValueError("Bounded MIRACL transfer exceeded 35 MB")
        data = self.source.read(min(size if size >= 0 else remaining + 1, remaining + 1))
        self.meter[0] += len(data)
        if self.meter[0] > MAX_TRANSFER_BYTES:
            raise ValueError("Bounded MIRACL transfer exceeded 35 MB")
        return data


def shard_rows(language: str, meter: list[int]):
    url = ("https://huggingface.co/datasets/miracl/miracl-corpus/resolve/main/"
           f"miracl-corpus-v1.0-{language}/docs-0.jsonl.gz")
    request = Request(url, headers={"User-Agent": "UltralocalTinyLMResearch/0.3"})
    with urlopen(request, timeout=30) as response:
        with gzip.GzipFile(fileobj=BoundedReader(response, meter)) as stream:
            for line in stream:
                yield json.loads(line)


def rows(language: str, offset: int, meter: list[int]) -> list[dict]:
    query = urlencode({"dataset": DATASET, "config": language, "split": "train",
                       "offset": offset, "length": 100})
    url = f"https://datasets-server.huggingface.co/rows?{query}"
    request = Request(url, headers={"User-Agent": "UltralocalTinyLMResearch/0.3"})
    for retry in range(4):
        try:
            with urlopen(request, timeout=30) as response:
                payload = response.read(MAX_RESPONSE_BYTES + 1)
            break
        except HTTPError as error:
            if error.code != 429 or retry == 3:
                raise
            time.sleep(3 * (retry + 1))
    if len(payload) > MAX_RESPONSE_BYTES:
        raise ValueError("Dataset viewer response exceeded 1 MB")
    meter[0] += len(payload)
    if meter[0] > MAX_TRANSFER_BYTES:
        raise ValueError("Bounded MIRACL transfer exceeded 35 MB")
    return [entry["row"] for entry in json.loads(payload)["rows"]]


def collect(output: Path, *, target_characters: int = 500_000,
            max_pages: int = 50, transport: str = "shard") -> Path:
    if output.exists():
        raise FileExistsError(output)
    if not 100_000 <= target_characters <= 4_000_000 or not 1 <= max_pages <= 300:
        raise ValueError("Requested sample exceeds the bounded range")
    output.mkdir(parents=True)
    document_path = output / "documents.jsonl"
    meter = [0]
    records: list[dict] = []
    seen_hashes: set[str] = set()
    grams: list[set[str]] = []
    for language in ("en", "id"):
        articles: dict[str, dict] = {}
        characters = 0
        if transport == "shard":
            entry_source = shard_rows(language, meter)
        elif transport == "viewer":
            entry_source = (entry for page_number in range(max_pages)
                            for entry in rows(language, page_number * 100, meter))
        else:
            raise ValueError("transport must be shard or viewer")
        try:
            for index, entry in enumerate(entry_source, 1):
                article_id = str(entry["docid"]).split("#", 1)[0]
                title = str(entry["title"])
                passage = re.sub(r"\s+", " ", str(entry["text"])).strip()
                if len(passage) < 80 or not re.search(r"[.!?]", passage):
                    continue
                if article_id not in articles:
                    articles[article_id] = {"title": title, "paragraphs": [], "characters": 0}
                article = articles[article_id]
                if article["characters"] < 14_000:
                    article["paragraphs"].append(passage)
                    article["characters"] += len(passage)
                    characters += len(passage)
                if index % 500 == 0:
                    print(f"{language}: passages={index} articles={len(articles)} "
                          f"characters={characters} transferred={meter[0] / 1_000_000:.2f}MB", flush=True)
                if characters >= target_characters:
                    break
        finally:
            entry_source.close()
        accepted = 0
        for article_id, article in articles.items():
            text = "\n\n".join(article["paragraphs"])[:14_000]
            if len(text) < 300:
                continue
            normalized = re.sub(r"\s+", " ", text).casefold()
            digest = hashlib.sha256(normalized.encode()).hexdigest()
            if digest in seen_hashes or near_duplicate(text, grams):
                continue
            seen_hashes.add(digest)
            title = article["title"]
            host = "en.wikipedia.org" if language == "en" else "id.wikipedia.org"
            record = {"language": language, "pageid": article_id, "title": title,
                      "qid": None, "snapshot_timestamp": SNAPSHOT,
                      "source_url": f"https://{host}/wiki/{quote(title.replace(' ', '_'))}",
                      "source_dataset": DATASET, "source_docid_prefix": article_id,
                      "text": text, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                      "normalized_sha256": digest,
                      "license": "Wikipedia CC BY-SA 3.0/GFDL; MIRACL repository metadata Apache-2.0"}
            with document_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            records.append(record)
            accepted += 1
        if accepted < 10:
            raise ValueError(f"Only {accepted} usable {language} articles; partial files retained")
        print(f"{language}: accepted_articles={accepted}", flush=True)
    atomic_json(output / "fetch.json", {"dataset": DATASET,
                 "source_snapshot": SNAPSHOT, "remote_bytes": meter[0],
                 "documents_sha256": file_sha256(document_path),
                 "characters_target_per_language": target_characters,
                 "transport": transport,
                 "documents_by_language": {language: sum(row["language"] == language for row in records)
                                           for language in ("en", "id")},
                 "license_note": "MIRACL metadata Apache-2.0; underlying Wikipedia article text remains CC BY-SA/GFDL with attribution/share-alike",
                 "human_authorship_basis": "MIRACL uses 2019-02-01 Wikipedia dumps, predating current generative chat models; individual edits cannot be certified as human-authored"})
    return document_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-characters", type=int, default=500_000)
    parser.add_argument("--max-pages", type=int, default=50)
    parser.add_argument("--transport", choices=("shard", "viewer"), default="shard")
    args = parser.parse_args()
    print(collect(args.output.resolve(), target_characters=args.target_characters,
                  max_pages=args.max_pages, transport=args.transport))


if __name__ == "__main__":
    main()
