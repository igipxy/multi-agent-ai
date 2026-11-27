"""Bounded public StoryWeaver acquisition and conservative text extraction.

No authentication, alternate identity, or automatic rights approval is used.
An HTTP 401/403 pauses acquisition. Only explicitly listed public URLs are fetched.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from experiments.evolution.foundation_v10.src.acquire import retry_delay
from .protocol import digest

HOST = "storyweaver.org.in"
USER_AGENT = "Ultralocal-Evolution-v0.10e/1.0 research"


class TextOnly(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.skip += 1
        elif tag in {"p", "br", "div"} and not self.skip:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.skip:
            self.skip -= 1
        elif tag in {"p", "div"} and not self.skip:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)

    def text(self):
        return "\n".join(" ".join(line.split()) for line in "".join(self.parts).splitlines()
                         if line.strip())


def parse_reader(raw: bytes) -> dict:
    payload = json.loads(raw.decode("utf-8"))
    data = payload["data"]
    if payload.get("ok") is not True or data.get("language") != "Bahasa Indonesia":
        raise ValueError("not a valid Indonesian reader response")
    parts = []
    for page in data["pages"]:
        parser = TextOnly()
        parser.feed(page.get("html", ""))
        if page["pageType"] == "StoryPage":
            parts.append(parser.text())
    text = "\n\n".join(part for part in parts if part)
    if len(text) < 100:
        raise ValueError("no usable narrative text")
    # Page types matter: attribution pages are not training text, but the
    # complete original response is retained for work-level rights review.
    return {"slug": data["slug"], "language": "id", "text": text,
            "is_translation": bool(data.get("isTranslation")),
            "reader_sha256": hashlib.sha256(raw).hexdigest(),
            "rights_reviewed": False}


def fetch_public(url: str, destination: Path, *, budget: dict,
                 opener=urllib.request.urlopen, sleeper=time.sleep,
                 max_attempts: int = 3, expected_sha256: str | None = None) -> dict:
    """Fetch one allowlisted URL with shared request/byte caps and atomic write."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname != HOST or parsed.username or parsed.password:
        raise ValueError("StoryWeaver HTTPS URLs only")
    if not (parsed.path.startswith("/api/v1/books-search") or
            parsed.path.startswith("/api/v1/stories/") and parsed.path.endswith("/read")):
        raise ValueError("URL is not an approved public listing or reader")
    if destination.exists():
        actual = digest(destination)
        if expected_sha256 is None or actual != expected_sha256:
            raise ValueError("existing response requires a matching expected SHA-256")
        return {"status": "verified_existing", "sha256": actual, "bytes": destination.stat().st_size}
    if budget["requests"] >= budget["max_requests"] or budget["bytes"] >= budget["max_bytes"]:
        raise RuntimeError("acquisition cap exhausted")
    pending = destination.with_name(destination.name + ".part")
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(max_attempts):
        if budget["requests"] >= budget["max_requests"]:
            raise RuntimeError("request cap exhausted")
        budget["requests"] += 1
        try:
            with opener(request, timeout=15) as response:
                final = urllib.parse.urlsplit(response.url)
                if final.scheme != "https" or final.hostname != HOST:
                    raise ValueError("redirect outside approved host")
                raw = response.read(budget["max_bytes"] - budget["bytes"] + 1)
            budget["bytes"] += len(raw)
            if budget["bytes"] > budget["max_bytes"]:
                raise RuntimeError("byte cap exhausted")
            pending.write_bytes(raw)
            actual = digest(pending)
            if expected_sha256 is not None and actual != expected_sha256:
                raise ValueError("download SHA-256 mismatch")
            os.replace(pending, destination)
            return {"status": "downloaded", "sha256": digest(destination), "bytes": len(raw)}
        except urllib.error.HTTPError as error:
            if error.code in (401, 403):
                raise PermissionError("public reader denied access; acquisition paused") from error
            if error.code not in (429, 500, 502, 503, 504) or attempt == max_attempts - 1:
                raise
            delay = retry_delay(error, attempt, jitter=0)
            if delay > 120:
                raise RuntimeError("server requested long pause") from error
            sleeper(delay)
        except (urllib.error.URLError, TimeoutError):
            if attempt == max_attempts - 1:
                raise
            sleeper(min(60, 2 ** attempt))
    raise RuntimeError("download retry limit")
