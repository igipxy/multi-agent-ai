"""Bounded public Let's Read text acquisition and conservative rights screening.

Only the documented public catalog and book-preview endpoints are fetched. A
server denial stops acquisition. Source JSON is retained before any extraction.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from experiments.evolution.foundation_v10.src.acquire import retry_delay
from .protocol import digest

HOST = "letsreadasia.org"
LANGUAGE_ID = "6260074016145408"
USER_AGENT = "Ultralocal-Evolution-v0.10e/1.0 research"
CATALOG = f"https://{HOST}/api/book/elastic/search/?lId={LANGUAGE_ID}&limit=100"
CATALOG_NEXT = f"https://{HOST}/api/book/elastic/search/?lId={LANGUAGE_ID}&limit=201"
BOOK_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")


def book_url(book_id: str) -> str:
    if not BOOK_ID.fullmatch(book_id):
        raise ValueError("invalid Let's Read book ID")
    return f"https://{HOST}/api/v5/book/preview/language/{LANGUAGE_ID}/book/{book_id}"


def _allowed(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    return (parsed.scheme == "https" and parsed.hostname == HOST and
            not parsed.username and not parsed.password and
            (url in (CATALOG, CATALOG_NEXT) or bool(re.fullmatch(
                rf"/api/v5/book/preview/language/{LANGUAGE_ID}/book/[0-9a-f-]{{36}}",
                parsed.path)) and not parsed.query))


def _save_budget(path: Path, budget: dict) -> None:
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(budget, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(pending, path)


def fetch_public(url: str, destination: Path, *, budget_path: Path,
                 opener=urllib.request.urlopen, sleeper=time.sleep,
                 max_attempts: int = 3, expected_sha256: str | None = None) -> dict:
    if not _allowed(url):
        raise ValueError("only approved public Let's Read API URLs are allowed")
    if not 1 <= max_attempts <= 3:
        raise ValueError("max_attempts must be 1-3")
    budget = json.loads(budget_path.read_text(encoding="utf-8"))
    if destination.exists():
        actual = digest(destination)
        if expected_sha256 is None or actual != expected_sha256:
            raise ValueError("existing file requires a matching expected SHA-256")
        return {"status": "verified_existing", "sha256": actual,
                "bytes": destination.stat().st_size}
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(max_attempts):
        if budget["requests"] >= budget["max_requests"] or budget["bytes"] >= budget["max_bytes"]:
            raise RuntimeError("approved acquisition cap exhausted")
        budget["requests"] += 1
        _save_budget(budget_path, budget)
        try:
            with opener(request, timeout=15) as response:
                final = urllib.parse.urlsplit(response.url)
                if final.scheme != "https" or final.hostname != HOST:
                    raise ValueError("redirect outside approved host")
                raw = response.read(budget["max_bytes"] - budget["bytes"] + 1)
            budget["bytes"] += len(raw)
            _save_budget(budget_path, budget)
            if budget["bytes"] > budget["max_bytes"]:
                raise RuntimeError("approved transfer cap exhausted")
            json.loads(raw.decode("utf-8"))  # reject corrupt or non-JSON responses
            pending = destination.with_name(destination.name + ".pending")
            pending.write_bytes(raw)
            actual = digest(pending)
            if expected_sha256 is not None and actual != expected_sha256:
                raise ValueError("response SHA-256 mismatch")
            os.replace(pending, destination)
            return {"status": "downloaded", "sha256": actual, "bytes": len(raw)}
        except urllib.error.HTTPError as error:
            if error.code in (401, 403):
                raise PermissionError("Let's Read denied access; acquisition paused") from error
            if error.code not in (429, 500, 502, 503, 504) or attempt == max_attempts - 1:
                raise
            delay = retry_delay(error, attempt, jitter=0)
            if delay > 120:
                raise RuntimeError("server requested a pause over 120 seconds") from error
            sleeper(delay)
        except (urllib.error.URLError, TimeoutError):
            if attempt == max_attempts - 1:
                raise
            sleeper(min(60, 2 ** attempt))
    raise RuntimeError("retry limit reached")


def catalog_candidates(raw: bytes) -> list[dict]:
    payload = json.loads(raw.decode("utf-8"))
    books = payload.get("other")
    if not isinstance(books, list):
        raise ValueError("catalog has no book list")
    return [{"id": row["id"], "title": row["name"].strip(),
             "license": row.get("license"), "family_id": row.get("masterBookId")}
            for row in books if row.get("license") == "CC-BY-4.0" and
            BOOK_ID.fullmatch(str(row.get("id", "")))]


def preview_summary(raw: bytes) -> dict:
    book = json.loads(raw.decode("utf-8"))
    if book.get("languageId") != LANGUAGE_ID or book.get("license") != "CC-BY-4.0":
        raise ValueError("Indonesian CC BY 4.0 text rights not established")
    pages = book.get("pages")
    if not isinstance(pages, list):
        raise ValueError("book pages missing")
    return {"id": book["id"], "title": book["name"].strip(),
            "family_id": book.get("masterBookId"), "license": book["license"],
            "original_url": book.get("originalUrl"), "authors": book.get("authors"),
            "contributors": book.get("contributingUsers"),
            "collaborators_by_role": book.get("collaboratorsByRole"),
            "master_metadata": book.get("masterBookMetaData"),
            "nonmaster_metadata": book.get("nonMasterMetaDatas"),
            "publisher": book.get("publisher"), "pages": len(pages),
            "source_sha256": hashlib.sha256(raw).hexdigest()}
