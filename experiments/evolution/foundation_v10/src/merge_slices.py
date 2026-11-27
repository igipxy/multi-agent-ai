"""Freeze nonoverlapping acquired batches into one provenance-tracked JSONL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.tinylm.src.tokenizer import file_sha256


def merge(output: Path, directories: list[Path], *, max_response_bytes: int = 50_000_000) -> dict:
    if output.exists() or output.with_suffix(".manifest.json").exists():
        raise FileExistsError(output)
    if not directories or not 1_000 <= max_response_bytes <= 50_000_000:
        raise ValueError("Provide sources and a bounded byte cap")
    sources, ranges = [], []
    total = 0
    for directory in directories:
        record = json.loads((directory / "combined.manifest.json").read_text(encoding="utf-8"))
        source = directory / record["combined_path"]
        if file_sha256(source) != record["combined_sha256"]:
            raise ValueError(f"Acquired slice changed: {source}")
        start = record["start_offset"]
        end = start + record["rows_per_language"]
        if any(start < previous_end and previous_start < end for previous_start, previous_end in ranges):
            raise ValueError("Acquired row-offset ranges overlap")
        ranges.append((start, end))
        total += record["actual_response_bytes"]
        sources.append({"path": str(source), "sha256": record["combined_sha256"],
                        "start_offset": start, "end_offset": end,
                        "response_bytes": record["actual_response_bytes"]})
    if total > max_response_bytes:
        raise ValueError("Acquired response bytes exceed approved ceiling")
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.name + ".pending")
    if pending.exists():
        raise FileExistsError(pending)
    try:
        with pending.open("wb") as destination:
            for source in sources:
                with Path(source["path"]).open("rb") as handle:
                    while chunk := handle.read(1024 * 1024):
                        destination.write(chunk)
        pending.replace(output)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    result = {"output": output.name, "sha256": file_sha256(output),
              "response_bytes": total, "sources": sources}
    manifest = output.with_suffix(".manifest.json")
    pending_manifest = manifest.with_name(manifest.name + ".pending")
    pending_manifest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    pending_manifest.replace(manifest)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-response-bytes", type=int, default=50_000_000)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(merge(args.output, args.directories,
                           max_response_bytes=args.max_response_bytes), indent=2))


if __name__ == "__main__":
    main()
