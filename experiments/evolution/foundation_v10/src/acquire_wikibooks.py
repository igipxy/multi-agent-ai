"""Bounded, resumable educational-text sample from English/Indonesian Wikibooks.

Pages remain a separate CC BY-SA 4.0 track. Nothing here mixes them into a
model corpus. Page revision IDs and history links are retained for attribution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from experiments.tinylm.src.tokenizer import file_sha256
from .acquire import MAX_RETRY_SLEEP, retry_delay

CATEGORIES = {
    "en": ("Category:Book:Wikijunior:How Things Work",),
    "id": ("Kategori:Matematika", "Kategori:Biologi"),
}


class Paragraphs(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.parts: list[str] = []
        self.current: list[str] = []

    def handle_starttag(self, tag: str, _attrs: list[tuple[str, str | None]]) -> None:
        if tag == "p":
            self.depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "p" and self.depth:
            self.depth -= 1
            paragraph = " ".join("".join(self.current).split())
            if paragraph:
                self.parts.append(paragraph)
            self.current = []

    def handle_data(self, data: str) -> None:
        if self.depth:
            self.current.append(data)


def plain_paragraphs(html: str) -> str:
    parser = Paragraphs()
    parser.feed(html)
    return "\n\n".join(parser.parts)


def training_row(record: dict) -> dict:
    return {"language": record["language"], "source_id": f"wikibooks_{record['language']}_educational",
            "group_id": f"wikibooks:{record['language']}:{record['pageid']}",
            "document_id": f"wikibooks:{record['language']}:{record['pageid']}:{record['revid']}",
            "url": record["url"], "genre": "educational", "text": record["text"]}


def freeze_completed_pages(directory: Path, output: Path) -> dict:
    """Preserve verified page records when an API limit interrupts collection."""
    if output.exists() or output.with_suffix(".manifest.json").exists():
        raise FileExistsError(output)
    index_path = directory / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    rows, skipped, bytes_read = [], [], index["index_response_bytes"]
    for page in index["pages"]:
        path = directory / f"{page['language']}_{page['pageid']}.json"
        if not path.exists():
            skipped.append(page["pageid"])
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record["pageid"] != page["pageid"] or record["language"] != page["language"] or
                record["text_sha256"] != hashlib.sha256(record["text"].encode()).hexdigest()):
            raise ValueError(f"Corrupted saved page {path}")
        bytes_read += record["remote_bytes"]
        if record.get("revid") and len(record["text"]) >= 200:
            rows.append(training_row(record))
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.name + ".pending")
    with pending.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    pending.replace(output)
    manifest = {"index_sha256": file_sha256(index_path), "output_sha256": file_sha256(output),
                "remote_bytes_saved": bytes_read, "accepted": len(rows), "unfinished_page_ids": skipped,
                "license": "Wikibooks CC BY-SA 4.0; retain revision links and review page exceptions",
                "status": "partial source sample; separate track, not yet a balanced bilingual corpus"}
    manifest_path = output.with_suffix(".manifest.json")
    pending_manifest = manifest_path.with_name(manifest_path.name + ".pending")
    pending_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pending_manifest.replace(manifest_path)
    return manifest


def api_request(language: str, params: dict[str, str | int], *, timeout: int,
                attempts: int, remaining: int) -> tuple[dict, int, str]:
    if language not in CATEGORIES or remaining < 1_000:
        raise ValueError("Invalid language or exhausted transfer budget")
    host = f"https://{language}.wikibooks.org/w/api.php"
    url = host + "?" + urllib.parse.urlencode({**params, "format": "json"})
    request = urllib.request.Request(url, headers={"User-Agent": "Ultralocal-Evolution-v0.10b/1.0 research (local corpus audit)"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.url.split("?", 1)[0] != host:
                    raise ValueError("Unexpected Wikibooks redirect")
                raw = response.read(min(1_000_001, remaining + 1))
            break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as error:
            transient = not isinstance(error, urllib.error.HTTPError) or error.code in (429, 500, 502, 503, 504)
            if not transient or attempt == attempts - 1:
                raise
            delay = retry_delay(error, attempt)
            if delay > MAX_RETRY_SLEEP:
                raise  # Respect a long server cooldown by pausing this bounded run.
            time.sleep(delay)
    if len(raw) > min(1_000_000, remaining):
        raise ValueError("Bounded response size exceeded")
    payload = json.loads(raw)
    if "error" in payload:
        raise ValueError(f"Wikibooks API error: {payload['error'].get('code', 'unknown')}")
    return payload, len(raw), hashlib.sha256(raw).hexdigest()


def acquire(directory: Path, *, max_pages_per_language: int = 60,
            max_response_bytes: int = 15_000_000, interval: float = 1.0,
            timeout: int = 15, attempts: int = 2) -> dict:
    if not 1 <= max_pages_per_language <= 200 or not 1_000 <= max_response_bytes <= 15_000_000:
        raise ValueError("Invalid bounded page or transfer limit")
    if not 0 <= interval <= 10 or not 1 <= timeout <= 120 or not 1 <= attempts <= 8:
        raise ValueError("Invalid timing limits")
    directory.mkdir(parents=True, exist_ok=True)
    combined = directory / "combined.jsonl"
    if combined.exists():
        raise FileExistsError(combined)
    index_path = directory / "index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if index["max_pages_per_language"] != max_pages_per_language:
            raise ValueError("Cannot resume with a changed page limit")
    else:
        pages: list[dict] = []
        response_bytes = 0
        for language, categories in CATEGORIES.items():
            seen: set[int] = set()
            for category in categories:
                payload, size, digest = api_request(language, {"action": "query", "generator": "categorymembers",
                    "gcmtitle": category, "gcmlimit": 100, "prop": "info"},
                    timeout=timeout, attempts=attempts, remaining=max_response_bytes-response_bytes)
                response_bytes += size
                for page in payload.get("query", {}).get("pages", {}).values():
                    if page["title"].startswith(("Category:", "Kategori:")):
                        continue
                    if page["pageid"] not in seen and sum(item["language"] == language for item in pages) < max_pages_per_language:
                        pages.append({"language": language, "pageid": page["pageid"],
                                      "title": page["title"], "category": category,
                                      "index_response_sha256": digest})
                        seen.add(page["pageid"])
                time.sleep(interval)
        index = {"max_pages_per_language": max_pages_per_language, "index_response_bytes": response_bytes,
                 "pages": pages, "source": "Wikibooks categorymembers and parse API; CC BY-SA 4.0 with page attribution"}
        pending = index_path.with_suffix(".pending")
        pending.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
        pending.replace(index_path)
    response_bytes = index["index_response_bytes"]
    for page in index["pages"]:
        saved = directory / f"{page['language']}_{page['pageid']}.json"
        if saved.exists():
            response_bytes += json.loads(saved.read_text(encoding="utf-8"))["remote_bytes"]
    if response_bytes > max_response_bytes:
        raise ValueError("Saved pages exceed transfer budget")
    accepted, rejected = [], []
    for page in index["pages"]:
        language, pageid = page["language"], page["pageid"]
        path = directory / f"{language}_{pageid}.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["pageid"] != pageid or record["language"] != language or record["text_sha256"] != hashlib.sha256(record["text"].encode()).hexdigest():
                raise ValueError(f"Corrupted saved page {path}")
        else:
            payload, size, digest = api_request(language, {"action": "parse", "pageid": pageid,
                "prop": "text|revid"}, timeout=timeout, attempts=attempts,
                remaining=max_response_bytes-response_bytes)
            response_bytes += size
            parsed = payload.get("parse", {})
            raw_html = parsed.get("text", {}).get("*", "")
            text = plain_paragraphs(raw_html)
            record = {**page, "revid": parsed.get("revid"),
                      "url": f"https://{language}.wikibooks.org/w/index.php?oldid={parsed.get('revid')}",
                      "text": text, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                      "response_sha256": digest, "remote_bytes": size}
            pending = path.with_suffix(".pending")
            pending.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            pending.replace(path)
            time.sleep(interval)
        if not record.get("revid") or len(record["text"]) < 200:
            rejected.append({"pageid": pageid, "reason": "short_or_missing_revision"})
        else:
            accepted.append(record)
    if response_bytes > max_response_bytes:
        raise ValueError("Stored response budget exceeded")
    pending = combined.with_suffix(".pending")
    with pending.open("w", encoding="utf-8") as handle:
        for record in accepted:
            handle.write(json.dumps(training_row(record), ensure_ascii=False) + "\n")
    pending.replace(combined)
    manifest = {"index_sha256": file_sha256(index_path), "combined_sha256": file_sha256(combined),
                "remote_bytes": response_bytes, "accepted": len(accepted), "rejected": rejected,
                "page_count": len(index["pages"]),
                "language_pages": {language: sum(page["language"] == language for page in index["pages"])
                                   for language in CATEGORIES},
                "license": "Wikibooks CC BY-SA 4.0; check individual page exceptions before redistribution",
                "provenance": "Each record includes page ID, revision ID and attribution/history URL; individual human authorship unverified"}
    manifest_path = directory / "combined.manifest.json"
    pending_manifest = manifest_path.with_name(manifest_path.name + ".pending")
    pending_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pending_manifest.replace(manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--freeze-partial", type=Path,
                        help="Freeze completed verified pages to a separate file without network requests")
    parser.add_argument("--max-pages-per-language", type=int, default=60)
    parser.add_argument("--max-response-bytes", type=int, default=15_000_000)
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args()
    if args.freeze_partial:
        print(json.dumps(freeze_completed_pages(args.directory, args.freeze_partial), indent=2))
    else:
        print(json.dumps(acquire(args.directory, max_pages_per_language=args.max_pages_per_language,
                                 max_response_bytes=args.max_response_bytes,
                                 interval=args.interval), indent=2))


if __name__ == "__main__":
    main()
