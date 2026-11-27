"""Run the user-approved, 10 MB / 40-request first Wikisource slice.

Only Azab dan Sengsara chapters are imported here. The 1972 Sengsara edition
remains deferred until its transcribed chapter structure and edition rights
are reviewed. This script is resumable; verified requests are not downloaded again.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .acquire import atomic_json, download, sha256, wikimedia_query
from .ingest import clean_text, extract_wikisource

ROOT = Path(__file__).resolve().parent
WORK = "Azab dan Sengsara"
WORK_ID = "azab-dan-sengsara-1920-wikisource"
CAP = 10_000_000


def run(*, sleep=time.sleep) -> dict:
    raw_dir = ROOT / "raw"
    raw_dir.mkdir(exist_ok=True)
    total_requests, remote_bytes, results, records = 0, 0, [], []
    for chapter in range(1, 10):
        title = f"{WORK}/Bab {chapter}"
        discovery = raw_dir / f"azab-bab{chapter}-discovery.json"
        pinned = raw_dir / f"azab-bab{chapter}-pinned.json"
        for path, url in ((discovery, wikimedia_query(title)),):
            was_missing = not path.exists()
            info = download(url, path, max_bytes=min(500_000, CAP - remote_bytes))
            remote_bytes += info["bytes"] if was_missing else 0
            total_requests += int(was_missing)
            if was_missing: sleep(1)
        page_title, _, revision = extract_wikisource(discovery.read_bytes())
        if page_title != title: raise ValueError("Unexpected chapter title")
        was_missing = not pinned.exists()
        info = download(wikimedia_query(title, revision=revision), pinned,
                        max_bytes=min(500_000, CAP - remote_bytes))
        remote_bytes += info["bytes"] if was_missing else 0
        total_requests += int(was_missing)
        if was_missing: sleep(1)
        pinned_title, content, pinned_revision = extract_wikisource(pinned.read_bytes())
        if pinned_title != title or pinned_revision != revision:
            raise ValueError("Pinned chapter revision changed")
        cleaned = clean_text(content)
        results.append({"chapter": chapter, "revision": revision, "raw_sha256": sha256(pinned),
                        "text_sha256": sha256_text(cleaned), "characters": len(cleaned),
                        "url": f"https://id.wikisource.org/w/index.php?title=Azab_dan_Sengsara/Bab_{chapter}&oldid={revision}"})
        # Preserve document boundaries. Corpus builder will near-deduplicate globally.
        records.append({"work_id": WORK_ID, "source_id": "wikisource_indonesian_narrative_v10d",
                        "group_id": f"work:{WORK_ID}", "document_id": f"{WORK_ID}:chapter:{chapter}",
                        "language": "id", "genre": "narrative", "source_url":
                        "https://id.wikisource.org/wiki/Azab_dan_Sengsara", "url": results[-1]["url"],
                        "revision": revision, "text": cleaned})
        if total_requests > 40 or remote_bytes > CAP:
            raise ValueError("Approved acquisition budget exceeded")
    output = ROOT / "acquired-azab-20261019.jsonl"
    if output.exists():
        raise FileExistsError("Versioned text output already exists")
    pending = output.with_name(output.name + ".pending")
    with pending.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    pending.replace(output)
    manifest = {"work_id": WORK_ID, "requests_this_run": total_requests,
                "bytes_transferred_this_run": remote_bytes, "chapters": results,
                "output_sha256": sha256(output), "source": "Indonesian Wikisource official API",
                "license_note": "Original work PD Indonesia; site transcription CC BY-SA 4.0; preserve revision/history URLs and cleaning notice"}
    atomic_json(ROOT / "acquired-azab-20261019.manifest.json", manifest)
    return manifest


def sha256_text(value: str) -> str:
    import hashlib
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
