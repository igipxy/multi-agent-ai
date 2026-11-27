"""Acquire the approved substitute from revision-pinned Wikisource chapters.

The previous 18 requests / 586776 bytes remain charged to the same approval.
Only the seven narrative sections of the original-spelling 1918 scan are used.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .acquire import atomic_json, download, sha256, wikimedia_query
from .ingest import clean_text, extract_wikisource

ROOT = Path(__file__).resolve().parent
WORK = "Si Djamin dan Si Djohan"
WORK_ID = "si-djamin-si-djohan-1918-wikisource"
CAP_BYTES = 10_000_000
CAP_REQUESTS = 40
PRIOR_BYTES = 586_776
PRIOR_REQUESTS = 18


def run(*, sleep=time.sleep) -> dict:
    prior_manifest = ROOT / "acquired-djamin-20261019.manifest.json"
    if prior_manifest.exists():
        saved = json.loads(prior_manifest.read_text(encoding="utf-8"))
        target = ROOT / "acquired-djamin-20261019.jsonl"
        if not target.exists() or sha256(target) != saved["output_sha256"]:
            raise ValueError("Previously acquired substitute hash mismatch")
        return saved
    rights = json.loads((ROOT / "rights_substitute.json").read_text(encoding="utf-8"))[0]
    if rights["work_id"] != WORK_ID or rights["approved"] is not True:
        raise ValueError("Substitute rights review is not approved")
    raw_dir = ROOT / "raw"
    raw_dir.mkdir(exist_ok=True)
    spent_bytes = 0
    spent_requests = 0
    records, chapters = [], []
    for number in range(1, 8):
        title = f"{WORK}/Bagian {number}"
        discovery = raw_dir / f"djamin-bagian{number}-discovery.json"
        pinned = raw_dir / f"djamin-bagian{number}-pinned.json"
        for path, revision in ((discovery, None), (pinned, "from_discovery")):
            if PRIOR_REQUESTS + spent_requests >= CAP_REQUESTS and not path.exists():
                raise ValueError("Approved request cap reached")
            if revision == "from_discovery":
                found_title, _, pinned_id = extract_wikisource(discovery.read_bytes())
                if found_title != title:
                    raise ValueError("Unexpected chapter title")
                url = wikimedia_query(title, revision=pinned_id)
            else:
                url = wikimedia_query(title)
            was_missing = not path.exists()
            remaining = CAP_BYTES - PRIOR_BYTES - spent_bytes
            if was_missing and remaining <= 0:
                raise ValueError("Approved byte cap reached")
            info = download(url, path, max_bytes=min(400_000, max(1, remaining)))
            if was_missing:
                spent_requests += 1
                spent_bytes += info["bytes"]
                sleep(1)
        page_title, content, revision = extract_wikisource(pinned.read_bytes())
        if page_title != title or revision != pinned_id:
            raise ValueError("Pinned revision mismatch")
        cleaned = clean_text(content)
        url = f"https://id.wikisource.org/w/index.php?title=Si_Djamin_dan_Si_Djohan/Bagian_{number}&oldid={revision}"
        chapters.append({"section": number, "revision": revision, "raw_sha256": sha256(pinned),
                         "text_sha256": hashlib.sha256(cleaned.encode("utf-8")).hexdigest(),
                         "characters": len(cleaned), "url": url})
        records.append({"work_id": WORK_ID, "source_id": "wikisource_djamin_1918_v10d",
                        "group_id": f"work:{WORK_ID}", "document_id": f"{WORK_ID}:section:{number}",
                        "language": "id", "genre": "narrative", "source_url": rights["source_url"],
                        "url": url, "revision": revision, "text": cleaned})
    target = ROOT / "acquired-djamin-20261019.jsonl"
    if target.exists():
        if len(target.read_text(encoding="utf-8").splitlines()) != 7:
            raise ValueError("Existing substitute output is incomplete")
    else:
        pending = target.with_name(target.name + ".pending")
        with pending.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        pending.replace(target)
    result = {"work_id": WORK_ID, "source": "Indonesian Wikisource official API",
              "previous_requests": PRIOR_REQUESTS, "previous_bytes": PRIOR_BYTES,
              "substitute_requests": spent_requests, "substitute_bytes": spent_bytes,
              "cumulative_requests": PRIOR_REQUESTS + spent_requests,
              "cumulative_bytes": PRIOR_BYTES + spent_bytes,
              "sections": chapters, "output_sha256": sha256(target),
              "scan_url": "https://id.wikisource.org/wiki/Berkas:Si_Djamin_dan_si_Djohan.pdf"}
    if result["cumulative_requests"] > CAP_REQUESTS or result["cumulative_bytes"] > CAP_BYTES:
        raise ValueError("Approved acquisition cap exceeded")
    atomic_json(ROOT / "acquired-djamin-20261019.manifest.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
