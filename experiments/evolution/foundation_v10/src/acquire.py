"""Explicitly bounded MIRACL passage acquisition from Hugging Face Dataset Viewer.

Passages retain their 2019 Wikipedia article ID, URL, language, and source track.
The caller must review the output and register its source before corpus preparation.
No existing file is overwritten and no other host is contacted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from experiments.tinylm.src.tokenizer import file_sha256

HOST = "https://datasets-server.huggingface.co/rows"
MAX_RETRY_SLEEP = 120.0


def retry_delay(error: BaseException, attempt: int, *, jitter: float = 0.25) -> float:
    """Honor Retry-After (seconds or HTTP date), otherwise bounded backoff."""
    header = error.headers.get("Retry-After") if isinstance(error, urllib.error.HTTPError) else None
    if header:
        try:
            seconds = float(header)
        except ValueError:
            try:
                seconds = (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError):
                seconds = 0
        if seconds > 0:
            return seconds
    return min(60.0, 2.0 ** attempt) + random.uniform(0, jitter)


def acquire(output: Path, *, rows_per_language: int, start_offset: int = 50000,
            max_bytes: int = 2_000_000, timeout: int = 15,
            request_interval: float = 1.0, max_attempts: int = 3,
            retry_jitter: float = 0.25) -> dict:
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= rows_per_language <= 10_000 or not 0 <= start_offset:
        raise ValueError("Rows must be 1-10000 per language and offset nonnegative")
    if not 1_000 <= max_bytes <= 50_000_000:
        raise ValueError("Bounded transfer cap must be 1 KB to 50 MB")
    if not 0 <= request_interval <= 10:
        raise ValueError("Request interval must be between 0 and 10 seconds")
    if not 1 <= max_attempts <= 8 or not 0 <= retry_jitter <= 2 or not 1 <= timeout <= 120:
        raise ValueError("Invalid bounded retry or timeout settings")
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.name + ".pending")
    if pending.exists():
        raise FileExistsError(pending)
    bytes_read = 0
    counts = {"en": 0, "id": 0}
    try:
        with pending.open("w", encoding="utf-8") as handle:
            for language in counts:
                for offset in range(start_offset, start_offset + rows_per_language, 100):
                    length = min(100, start_offset + rows_per_language - offset)
                    query = urllib.parse.urlencode({"dataset": "miracl/miracl-corpus",
                                                    "config": language, "split": "train",
                                                    "offset": offset, "length": length})
                    request = urllib.request.Request(HOST + "?" + query,
                                                     headers={"User-Agent": "Ultralocal-Evolution-v0.10/1.0 research"})
                    for attempt in range(max_attempts):
                        try:
                            with urllib.request.urlopen(request, timeout=timeout) as response:
                                if response.url.split("?", 1)[0] != HOST:
                                    raise ValueError("Unexpected redirect outside approved data host")
                                raw = response.read(min(max_bytes - bytes_read + 1, 5_000_001))
                            break
                        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as error:
                            transient = not isinstance(error, urllib.error.HTTPError) or error.code in (429, 500, 502, 503, 504)
                            if not transient or attempt == max_attempts - 1:
                                raise
                            delay = retry_delay(error, attempt, jitter=retry_jitter)
                            if delay > MAX_RETRY_SLEEP:
                                raise  # Pause instead of retrying sooner than the server permits.
                            time.sleep(delay)
                    bytes_read += len(raw)
                    if bytes_read > max_bytes or len(raw) > 5_000_000:
                        raise ValueError("Bounded download byte limit exceeded")
                    payload = json.loads(raw)
                    if not isinstance(payload.get("rows"), list) or len(payload["rows"]) != length:
                        raise ValueError("Incomplete or malformed Dataset Viewer response")
                    for item in payload["rows"]:
                        row = item["row"]
                        docid = str(row["docid"])
                        article_id = docid.split("#", 1)[0]
                        text = row["text"]
                        record = {"language": language, "source_id": "miracl_2019_wikipedia",
                                  "group_id": f"wiki:{language}:{article_id}",
                                  "document_id": f"miracl:{language}:{docid}",
                                  "url": f"https://{language}.wikipedia.org/w/index.php?curid={article_id}",
                                  "genre": "encyclopedia", "text": text,
                                  "source_row": item["row_idx"],
                                  "source_text_sha256": hashlib.sha256(text.encode()).hexdigest()}
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        counts[language] += 1
                    if request_interval:
                        time.sleep(request_interval)
        pending.replace(output)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    record = {"source_url": "https://huggingface.co/datasets/miracl/miracl-corpus",
              "api_url": HOST, "observed_hub_revision": "d921ec7",
              "api_revision_pinned": False, "source_snapshot": "2019-02-01",
              "requested_rows_per_language": rows_per_language, "start_offset": start_offset,
              "accepted_raw_rows": counts, "remote_bytes": bytes_read,
              "output_sha256": file_sha256(output),
              "license_note": "MIRACL metadata Apache-2.0; Wikipedia underlying text CC BY-SA/GFDL; preserve source page attribution",
              "human_authorship_note": "2019 community edited text; individual human authorship cannot be proven",
              "reproducibility_note": "Dataset Viewer /rows does not accept a revision parameter; exact acquired output is fixed by its SHA-256."}
    manifest = output.with_suffix(".manifest.json")
    pending_manifest = manifest.with_name(manifest.name + ".pending")
    pending_manifest.write_text(json.dumps(record, indent=2), encoding="utf-8")
    pending_manifest.replace(manifest)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows-per-language", type=int, required=True)
    parser.add_argument("--start-offset", type=int, default=50000)
    parser.add_argument("--max-bytes", type=int, default=2_000_000)
    parser.add_argument("--request-interval", type=float, default=1.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=15)
    args = parser.parse_args()
    print(json.dumps(acquire(args.output, rows_per_language=args.rows_per_language,
                             start_offset=args.start_offset, max_bytes=args.max_bytes,
                             request_interval=args.request_interval,
                             max_attempts=args.max_attempts, timeout=args.timeout), indent=2))


if __name__ == "__main__":
    main()
