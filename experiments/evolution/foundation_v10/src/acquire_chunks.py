"""Resume a bounded MIRACL collection by verified, immutable small slices."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from experiments.tinylm.src.tokenizer import file_sha256

from .acquire import acquire


def quarantine_interrupted(path: Path) -> None:
    """Keep incomplete bytes for audit, then allow a clean bounded retry."""
    if path.exists():
        destination = path.with_name(path.name + ".interrupted")
        if destination.exists():
            raise FileExistsError(destination)
        path.replace(destination)


def collect(directory: Path, *, start_offset: int, rows_per_language: int,
            chunk_rows: int = 100, max_response_bytes: int = 50_000_000,
            request_interval: float = 1.0, max_attempts: int = 3,
            timeout: int = 15) -> dict:
    if not 1 <= chunk_rows <= 100 or not 1 <= rows_per_language <= 50_000:
        raise ValueError("Invalid bounded slice or total row count")
    if not 1_000 <= max_response_bytes <= 50_000_000:
        raise ValueError("Total response-byte cap must be 1 KB to 50 MB")
    if start_offset < 0:
        raise ValueError("Offset must be nonnegative")
    directory.mkdir(parents=True, exist_ok=True)
    combined = directory / "combined.jsonl"
    if combined.exists():
        raise FileExistsError("Completed acquisition is immutable")
    parts = []
    response_bytes = 0
    end = start_offset + rows_per_language
    for offset in range(start_offset, end, chunk_rows):
        count = min(chunk_rows, end - offset)
        part = directory / f"rows_{offset:08d}_{count:03d}.jsonl"
        record_path = part.with_suffix(".manifest.json")
        quarantine_interrupted(part.with_name(part.name + ".pending"))
        if part.exists() != record_path.exists():
            quarantine_interrupted(part)
            quarantine_interrupted(record_path)
        if part.exists():
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if (record["start_offset"] != offset or
                    record["requested_rows_per_language"] != count or
                    record["accepted_raw_rows"] != {"en": count, "id": count} or
                    record["output_sha256"] != file_sha256(part)):
                raise ValueError(f"Previously acquired slice changed: {part}")
        else:
            remaining = max_response_bytes - response_bytes
            if remaining < 1_000:
                raise ValueError("Cumulative response-byte budget exhausted")
            record = acquire(part, rows_per_language=count, start_offset=offset,
                             max_bytes=min(remaining, 50_000_000),
                             request_interval=request_interval,
                             max_attempts=max_attempts, timeout=timeout)
        response_bytes += record["remote_bytes"]
        if response_bytes > max_response_bytes:
            raise ValueError("Cumulative response-byte budget exceeded")
        parts.append({"path": part.name, "sha256": record["output_sha256"],
                      "remote_bytes": record["remote_bytes"],
                      "rows": record["accepted_raw_rows"]})
        if len(parts) % 10 == 0:
            print(f"Verified {len(parts)} slices; {response_bytes} response bytes",
                  file=sys.stderr, flush=True)
    pending = directory / "combined.jsonl.pending"
    quarantine_interrupted(pending)
    try:
        with pending.open("wb") as output:
            for item in parts:
                with (directory / item["path"]).open("rb") as source:
                    while chunk := source.read(1024 * 1024):
                        output.write(chunk)
        pending.replace(combined)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    result = {"start_offset": start_offset, "rows_per_language": rows_per_language,
              "max_response_bytes": max_response_bytes,
              "actual_response_bytes": response_bytes, "parts": parts,
              "combined_path": combined.name, "combined_sha256": file_sha256(combined)}
    manifest = directory / "combined.manifest.json"
    pending_manifest = manifest.with_name(manifest.name + ".pending")
    pending_manifest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    pending_manifest.replace(manifest)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--start-offset", type=int, default=50000)
    parser.add_argument("--rows-per-language", type=int, required=True)
    parser.add_argument("--chunk-rows", type=int, default=100)
    parser.add_argument("--max-response-bytes", type=int, default=50_000_000)
    parser.add_argument("--request-interval", type=float, default=1.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=15)
    args = parser.parse_args()
    print(json.dumps(collect(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
