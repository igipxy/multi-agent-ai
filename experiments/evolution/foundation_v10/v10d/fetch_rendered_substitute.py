"""Fetch rendered, revision-pinned transclusions for the scan-backed substitute.

The Wikitext section pages contain <pages> transclusion directives, not prose.
This stage uses the official MediaWiki parse API without downloading the scan.
"""
from __future__ import annotations

import json
import time
import urllib.parse
from pathlib import Path

from .acquire import atomic_json, download, sha256

ROOT = Path(__file__).resolve().parent
CAP_BYTES = 10_000_000
CAP_REQUESTS = 40
PREVIOUS_BYTES = 594_644
PREVIOUS_REQUESTS = 32


def run(*, sleep=time.sleep) -> dict:
    prior_manifest = ROOT / "rendered-djamin-20261019.manifest.json"
    if prior_manifest.exists():
        saved = json.loads(prior_manifest.read_text(encoding="utf-8"))
        for page in saved["pages"]:
            cached = ROOT / "raw" / f"djamin-bagian{page['section']}-rendered.json"
            if not cached.exists() or sha256(cached) != page["sha256"]:
                raise ValueError("Previously rendered substitute hash mismatch")
        return saved
    original = json.loads((ROOT / "acquired-djamin-20261019.manifest.json").read_text(encoding="utf-8"))
    if original["cumulative_requests"] != PREVIOUS_REQUESTS or original["cumulative_bytes"] != PREVIOUS_BYTES:
        raise ValueError("Previous acquisition totals changed")
    ledger_path = ROOT / "rendered-djamin-attempts-20261019.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {"failed_attempts": 0}
    spent_bytes = sum(path.stat().st_size for path in (ROOT / "raw").glob("djamin-bagian*-rendered.json"))
    spent_requests = sum(1 for _ in (ROOT / "raw").glob("djamin-bagian*-rendered.json")) + ledger["failed_attempts"]
    pages = []
    for section in original["sections"]:
        number, revision = section["section"], section["revision"]
        path = ROOT / "raw" / f"djamin-bagian{number}-rendered.json"
        if not path.exists() and PREVIOUS_REQUESTS + spent_requests >= CAP_REQUESTS:
            raise ValueError("Approved request cap reached")
        args = {"action": "parse", "oldid": revision, "prop": "text|revid", "format": "json", "formatversion": "2"}
        url = "https://id.wikisource.org/w/api.php?" + urllib.parse.urlencode(args)
        missing = not path.exists()
        remaining = CAP_BYTES - PREVIOUS_BYTES - spent_bytes
        if missing and remaining <= 0:
            raise ValueError("Approved byte cap reached")
        try:
            info = download(url, path, max_bytes=min(1_000_000, max(1, remaining)), attempts=1)
        except Exception:
            if missing:
                ledger["failed_attempts"] += 1
                atomic_json(ledger_path, ledger)
            raise
        if missing:
            spent_requests += 1
            spent_bytes += info["bytes"]
            sleep(1)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if int(payload.get("parse", {}).get("revid", -1)) != revision:
            raise ValueError("Rendered revision does not match pinned source")
        if not isinstance(payload["parse"].get("text"), str):
            raise ValueError("Rendered text missing")
        pages.append({"section": number, "revision": revision, "sha256": sha256(path),
                      "bytes": path.stat().st_size})
    result = {"prior_requests": PREVIOUS_REQUESTS, "prior_bytes": PREVIOUS_BYTES,
              "render_requests": spent_requests, "render_bytes": spent_bytes,
              "cumulative_requests": PREVIOUS_REQUESTS + spent_requests,
              "cumulative_bytes": PREVIOUS_BYTES + spent_bytes, "pages": pages}
    atomic_json(ROOT / "rendered-djamin-20261019.manifest.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
