"""Bounded bilingual corpus from human-edited, pre-2019 Wikimedia revisions.

Only explicitly invoked --fetch reaches the network. Article text comes from
historical revisions, not generated summaries. Each page/QID stays in one split.
"""
from __future__ import annotations

import argparse
import hashlib
import html
from html.parser import HTMLParser
import json
import random
import re
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .prepare_data import pack_documents
from .tokenizer import SPECIAL_TOKENS, file_sha256, train_tokenizer
from .utils import ROOT, atomic_json

SITES = {
    "en": ("simple.wikipedia.org", ["Animals", "Plants", "Transport", "Education", "Health", "Sports", "Food and drink"]),
    "id": ("id.wikipedia.org", ["Hewan", "Tumbuhan", "Makanan", "Transportasi", "Pendidikan", "Kesehatan", "Olahraga"]),
}
CUTOFF = "2019-01-01T00:00:00Z"
MAX_RESPONSE = 1_600_000
MAX_TOTAL_REMOTE = 45_000_000


class Paragraphs(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.skip = 0
        self.part: list[str] = []
        self.paragraphs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "table", "sup"}:
            self.skip += 1
        if tag == "p" and not self.skip:
            self.depth += 1
            self.part = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "p" and self.depth:
            value = re.sub(r"\s+", " ", html.unescape("".join(self.part))).strip()
            if len(value) >= 35:
                self.paragraphs.append(value)
            self.depth -= 1
        if tag in {"script", "style", "table", "sup"} and self.skip:
            self.skip -= 1

    def handle_data(self, data: str) -> None:
        if self.depth and not self.skip:
            self.part.append(data)


def api(host: str, params: dict, meter: list[int]) -> dict:
    url = f"https://{host}/w/api.php?" + urlencode({**params, "format": "json"})
    request = Request(url, headers={"User-Agent": "UltralocalTinyLMResearch/0.3 (offline CPU research; contact via repository)"})
    for retry in range(4):
        time.sleep(0.7)
        try:
            with urlopen(request, timeout=25) as response:
                blob = response.read(MAX_RESPONSE + 1)
            break
        except HTTPError as error:
            if error.code != 429 or retry == 3:
                raise
            time.sleep(4 * (retry + 1))
    if len(blob) > MAX_RESPONSE:
        raise ValueError(f"API response exceeded {MAX_RESPONSE} bytes")
    meter[0] += len(blob)
    if meter[0] > MAX_TOTAL_REMOTE:
        raise ValueError("Bounded Wikimedia transfer exceeded 45 MB")
    payload = json.loads(blob)
    if "error" in payload:
        raise ValueError(f"Wikimedia API error: {payload['error']}")
    return payload


def candidates(host: str, categories: list[str], meter: list[int]) -> list[dict]:
    found: dict[int, dict] = {}
    for category in categories:
        payload = api(host, {"action": "query", "generator": "categorymembers",
                             "gcmtitle": f"Category:{category}" if host.startswith("simple") else f"Kategori:{category}",
                             "gcmnamespace": 0, "gcmlimit": 250, "prop": "pageprops",
                             "ppprop": "wikibase_item"}, meter)
        for page in payload.get("query", {}).get("pages", {}).values():
            if "pageid" in page:
                found[page["pageid"]] = {"pageid": page["pageid"], "title": page["title"],
                                          "qid": page.get("pageprops", {}).get("wikibase_item")}
    return list(found.values())


def historical_page(host: str, page: dict, meter: list[int]) -> dict | None:
    revision = api(host, {"action": "query", "pageids": page["pageid"],
                          "prop": "revisions", "rvprop": "ids|timestamp|content", "rvslots": "main", "rvlimit": 1,
                          "rvstart": CUTOFF, "rvdir": "older"}, meter)
    pages = list(revision.get("query", {}).get("pages", {}).values())
    if not pages or not pages[0].get("revisions"):
        return None
    rev = pages[0]["revisions"][0]
    markup = rev.get("slots", {}).get("main", {}).get("*", "")
    text = clean_wikitext(markup)[:14_000]
    if not 500 <= len(text) <= 14_000:
        return None
    normalized = re.sub(r"\s+", " ", text).casefold()
    return {**page, "revision_id": rev["revid"], "revision_timestamp": rev["timestamp"],
            "revision_url": f"https://{host}/w/index.php?oldid={rev['revid']}",
            "text": text, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "normalized_sha256": hashlib.sha256(normalized.encode()).hexdigest()}


def clean_wikitext(markup: str) -> str:
    """Extract readable prose conservatively from historical article Wikitext."""
    markup = re.sub(r"<ref\b[^>]*>.*?</ref\s*>|<ref\b[^>]*/>", "", markup, flags=re.I | re.S)
    markup = re.sub(r"<[^>]+>", " ", markup)
    # Remove nested templates and tables; they are metadata rather than prose.
    chars: list[str] = []
    stack: list[str] = []
    index = 0
    while index < len(markup):
        opener = markup[index:index + 2]
        if opener in ("{{", "{|"):
            stack.append("}}" if opener == "{{" else "|}")
            index += 2
        elif stack and markup.startswith(stack[-1], index):
            stack.pop()
            index += 2
        elif stack:
            index += 1
        else:
            chars.append(markup[index])
            index += 1
    text = "".join(chars)
    text = re.sub(r"\[\[(?:File|Image|Berkas|Kategori|Category):[^\]]*\]\]", "", text, flags=re.I)
    text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[(?:https?://)[^\s\]]+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"\[(?:https?://)[^\]]+\]", "", text)
    text = re.sub(r"'{2,5}", "", text)
    paragraphs = []
    for line in text.splitlines():
        line = html.unescape(re.sub(r"\s+", " ", line)).strip()
        if len(line) < 40 or line.startswith(("=", "*", "#", ";", ":", "|", "!")):
            continue
        if re.search(r"\b(?:ISBN|https?://)\b", line):
            continue
        paragraphs.append(line)
    return "\n\n".join(paragraphs)


def near_duplicate(text: str, previous: list[set[str]]) -> bool:
    words = re.findall(r"\w+", text.casefold())
    grams = {" ".join(words[i:i + 5]) for i in range(max(0, len(words) - 4))}
    for old in previous:
        if old and grams and min(len(grams), len(old)) / max(len(grams), len(old)) > 0.8:
            if len(grams & old) / len(grams | old) >= 0.8:
                return True
    previous.append(grams)
    return False


def fetch_corpus(output: Path, *, per_language: int = 100, seed: int = 2026) -> Path:
    if output.exists():
        raise FileExistsError(output)
    if not 10 <= per_language <= 160:
        raise ValueError("Per-language page count must be 10-160")
    output.mkdir(parents=True)
    path = output / "documents.jsonl"
    meter = [0]
    records = []
    seen_text: set[str] = set()
    grams: list[set[str]] = []
    for language, (host, categories) in SITES.items():
        pool = candidates(host, categories, meter)
        print(f"{language}: {len(pool)} candidate pages", flush=True)
        random.Random(seed + (0 if language == "en" else 1)).shuffle(pool)
        accepted = 0
        for attempted, page in enumerate(pool, 1):
            if accepted >= per_language:
                break
            if attempted % 10 == 1:
                print(f"{language}: attempted={attempted - 1} accepted={accepted}/{per_language}; "
                      f"{meter[0] / 1_000_000:.1f} MB fetched", flush=True)
            try:
                result = historical_page(host, page, meter)
            except (TimeoutError, OSError) as error:
                if isinstance(error, HTTPError) and error.code == 429:
                    raise
                continue
            if result is None or result["normalized_sha256"] in seen_text:
                continue
            if near_duplicate(result["text"], grams):
                continue
            seen_text.add(result["normalized_sha256"])
            result["language"] = language
            result["license"] = "CC BY-SA 4.0; attribution and share-alike required"
            records.append(result)
            accepted += 1
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            if attempted % 10 == 0 or accepted % 10 == 0:
                print(f"{language}: attempted={attempted} accepted={accepted}/{per_language}; "
                      f"{meter[0] / 1_000_000:.1f} MB fetched", flush=True)
        if accepted < 10:
            raise ValueError(f"Only {accepted} suitable historical {language} pages")
    atomic_json(output / "fetch.json", {"cutoff": CUTOFF, "remote_bytes": meter[0],
                 "documents": len(records), "language_counts": {lang: sum(r["language"] == lang for r in records)
                                                           for lang in SITES},
                 "documents_sha256": file_sha256(path), "source_sites": SITES,
                 "license": "Wikimedia text CC BY-SA 4.0; revision URLs provide attribution/history",
                 "human_authored_basis": "Community-edited historical revisions before widespread generative LLMs; individual authorship/automation cannot be proven for every passage"})
    return path


def prepare(documents: Path, output: Path, *, seed: int = 2026) -> Path:
    if output.exists():
        raise FileExistsError(output)
    rows = [json.loads(line) for line in documents.read_text(encoding="utf-8").splitlines()]
    if len(rows) < 20 or any(row.get("snapshot_timestamp", row.get("revision_timestamp", "9999")) >= "2020-01-01" for row in rows):
        raise ValueError("Need at least 20 documents from a pre-2020 source snapshot")
    group_splits = {}
    splits = {name: [] for name in ("train", "validation", "test")}
    for row in rows:
        key = row.get("qid") or f"{row['language']}:{row['pageid']}"
        number = int(hashlib.sha256((str(seed) + ":" + key).encode()).hexdigest()[:8], 16) % 10
        split = group_splits.setdefault(key, "train" if number < 8 else "validation" if number == 8 else "test")
        splits[split].append(row)
    if any(not splits[name] for name in splits):
        raise ValueError("At least one split is empty; fetch more pages")
    output.mkdir(parents=True)
    tokenizer_path = output / "tokenizer.json"
    tokenizer = train_tokenizer((row["text"] for row in splits["train"]), tokenizer_path, 8192)
    packed = {}
    for split, selected in splits.items():
        packed[split] = pack_documents([row["text"] for row in selected], tokenizer, output / f"{split}.bin")
        for language in ("en", "id"):
            part = [row["text"] for row in selected if row["language"] == language]
            if not part:
                raise ValueError(f"No {language} text in {split}")
            packed[f"{split}_{language}"] = pack_documents(part, tokenizer, output / f"{split}_{language}.bin")
    split_hashes = {split: [row["text_sha256"] for row in selected] for split, selected in splits.items()}
    stats = {split: {language: {"documents": sum(row["language"] == language for row in selected),
                                "characters": sum(len(row["text"]) for row in selected if row["language"] == language),
                                "tokens": packed[f"{split}_{language}"]["tokens"]}
                     for language in ("en", "id")} for split, selected in splits.items()}
    license_note = "Wikimedia text CC BY-SA; attribution and share-alike required"
    if any(row.get("source_dataset") == "miracl/miracl-corpus" for row in rows):
        license_note = ("MIRACL dataset metadata Apache-2.0; underlying 2019 Wikipedia text "
                        "CC BY-SA 3.0/GFDL, attribution and share-alike required")
    manifest = {"source": "v03_pre2020_wikipedia", "source_file_sha256": file_sha256(documents),
                "license": license_note,
                "split_method": "whole article/QID grouped by deterministic hash; five-gram near-duplicate filter before split",
                "split_document_sha256": split_hashes,
                "split_revisions": {split: [{key: row.get(key) for key in ("language", "title", "pageid", "snapshot_timestamp", "revision_id", "revision_timestamp", "revision_url", "source_url", "qid", "text_sha256")}
                                           for row in selected] for split, selected in splits.items()},
                "language_stats": stats,
                "tokenization_efficiency": {language: {
                    "sample_text": sample,
                    "sample_tokens": len(tokenizer.encode(sample, add_special_tokens=False).ids),
                    "sample_characters_per_token": len(sample) / len(tokenizer.encode(sample, add_special_tokens=False).ids),
                    "train_characters_per_token": stats["train"][language]["characters"] / stats["train"][language]["tokens"]
                } for language, sample in (("en", "The child carried a red bag to school."),
                                           ("id", "Anak itu membawa tas merah ke sekolah."))},
                "vocab_size": tokenizer.get_vocab_size(),
                "tokenizer_path": tokenizer_path.name, "tokenizer_sha256": file_sha256(tokenizer_path),
                "special_token_ids": {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS},
                "packed": packed}
    atomic_json(output / "manifest.json", manifest)
    return output / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--fetch-output", type=Path)
    parser.add_argument("--per-language", type=int, default=100)
    parser.add_argument("--documents", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.fetch:
        if args.fetch_output is None:
            raise ValueError("--fetch-output required")
        print(fetch_corpus(args.fetch_output.resolve(), per_language=args.per_language))
    else:
        if args.documents is None or args.output is None:
            raise ValueError("--documents and --output required")
        print(prepare(args.documents.resolve(), args.output.resolve()))


if __name__ == "__main__":
    main()
