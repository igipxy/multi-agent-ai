"""Bounded, resumable download of explicitly approved Wikimedia API URLs.

The caller supplies an approved URL, byte cap, and work rights record. Nothing
in this module selects or approves works, and it never follows redirects.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

ALLOWED_HOST = "id.wikisource.org"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        raise ValueError("Redirect refused")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def delay(error: Exception, attempt: int) -> float:
    header = error.headers.get("Retry-After") if isinstance(error, urllib.error.HTTPError) else None
    if header:
        try:
            seconds = float(header)
        except ValueError:
            try:
                seconds = (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError):
                seconds = 0
        if seconds > 120:
            raise TimeoutError("Server Retry-After exceeds 120 seconds; pause acquisition")
        if seconds > 0:
            return seconds
    return min(30, 2 ** attempt) + random.uniform(0, 0.25)


def download(url: str, destination: Path, *, max_bytes: int, expected_sha256: str | None = None,
             attempts: int = 3, timeout: int = 20, opener=None, sleeper=time.sleep) -> dict:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != ALLOWED_HOST or parsed.path != "/w/api.php":
        raise ValueError("Only the HTTPS Indonesian Wikisource API is allowed")
    if not 1 <= max_bytes <= 10_000_000 or not 1 <= attempts <= 5:
        raise ValueError("Invalid bounded acquisition budget")
    if destination.exists():
        digest = sha256(destination)
        if expected_sha256 and digest != expected_sha256:
            raise ValueError("Existing file hash differs from approved hash")
        return {"status": "verified_existing", "sha256": digest, "bytes": destination.stat().st_size}
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    open_url = opener or urllib.request.build_opener(NoRedirect()).open
    for attempt in range(attempts):
        offset = part.stat().st_size if part.exists() else 0
        if offset > max_bytes:
            raise ValueError("Partial file exceeds transfer cap")
        headers = {"User-Agent": "Ultralocal-Evolution-v0.10d/1.0 (bounded research)",
                   **({"Range": f"bytes={offset}-"} if offset else {})}
        request = urllib.request.Request(url, headers=headers)
        try:
            with open_url(request, timeout=timeout) as response:
                status = getattr(response, "status", 200)
                if offset and status != 206:
                    raise ValueError("Server did not honor Range; partial file preserved")
                if offset and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Invalid resume offset; partial file preserved")
                with part.open("ab" if offset else "wb") as output:
                    while True:
                        block = response.read(min(64 * 1024, max_bytes - output.tell() + 1))
                        if not block:
                            break
                        if output.tell() + len(block) > max_bytes:
                            raise ValueError("Download exceeds byte cap")
                        output.write(block)
            digest = sha256(part)
            if expected_sha256 and digest != expected_sha256:
                raise ValueError("Downloaded file SHA-256 mismatch")
            part.replace(destination)
            return {"status": "downloaded", "sha256": digest, "bytes": destination.stat().st_size}
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as error:
            retryable = not isinstance(error, urllib.error.HTTPError) or error.code in (429, 500, 502, 503, 504)
            if not retryable or attempt == attempts - 1:
                raise
            sleeper(delay(error, attempt))
    raise AssertionError("Unreachable")


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def wikimedia_query(title: str, *, revision: int | None = None) -> str:
    if not title or len(title) > 180 or title.startswith(("Special:", "User:", "Talk:")):
        raise ValueError("Invalid work title")
    args = {"action": "query", "prop": "revisions", "rvprop": "ids|timestamp|content",
            "rvslots": "main", "format": "json", "formatversion": "2", "titles": title}
    if revision is not None:
        args["rvstartid"] = str(revision)
        args["rvendid"] = str(revision)
    return f"https://{ALLOWED_HOST}/w/api.php?{urllib.parse.urlencode(args)}"
