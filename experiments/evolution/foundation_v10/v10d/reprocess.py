"""Reclean cached pinned pages after manual quality review; never redownload."""
from __future__ import annotations

import json
from pathlib import Path

from .acquire import atomic_json, sha256
from .ingest import clean_text, extract_wikisource

ROOT = Path(__file__).resolve().parent


def run() -> dict:
    prior = ROOT / "acquired-azab-20261019.jsonl"
    output = ROOT / "acquired-azab-clean-v2-20261019.jsonl"
    if output.exists(): raise FileExistsError(output)
    rows = [json.loads(line) for line in prior.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        chapter = int(row["document_id"].rsplit(":", 1)[1])
        raw = ROOT / "raw" / f"azab-bab{chapter}-pinned.json"
        title, content, revision = extract_wikisource(raw.read_bytes())
        if row["revision"] != revision or title != f"Azab dan Sengsara/Bab {chapter}":
            raise ValueError("Cached revision mismatch")
        row["text"] = clean_text(content)
        if row["text"].lstrip().startswith("|"):
            raise ValueError("Header residue after cleaning")
    pending = output.with_name(output.name + ".pending")
    with pending.open("w", encoding="utf-8") as target:
        for row in rows: target.write(json.dumps(row, ensure_ascii=False) + "\n")
    pending.replace(output)
    report = {"status": "cleaned_v2", "source_sha256": sha256(prior),
              "output_sha256": sha256(output), "chapters": len(rows)}
    atomic_json(ROOT / "acquired-azab-clean-v2-20261019.manifest.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
