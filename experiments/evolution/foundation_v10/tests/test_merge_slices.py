from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.evolution.foundation_v10.src.merge_slices import merge
from experiments.tinylm.src.tokenizer import file_sha256


def batch(root: Path, name: str, start: int) -> Path:
    directory = root / name
    directory.mkdir()
    source = directory / "combined.jsonl"
    source.write_text(json.dumps({"start": start}) + "\n", encoding="utf-8")
    (directory / "combined.manifest.json").write_text(json.dumps({
        "combined_path": source.name, "combined_sha256": file_sha256(source),
        "start_offset": start, "rows_per_language": 100,
        "actual_response_bytes": 600}), encoding="utf-8")
    return directory


def test_merge_checks_ranges_hashes_and_budget(tmp_path: Path) -> None:
    first = batch(tmp_path, "first", 1000)
    second = batch(tmp_path, "second", 1100)
    out = tmp_path / "merged.jsonl"
    with pytest.raises(ValueError, match="ceiling"):
        merge(out, [first, second], max_response_bytes=1_000)
    result = merge(out, [first, second], max_response_bytes=2_000)
    assert result["response_bytes"] == 1_200
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
    with pytest.raises(FileExistsError):
        merge(out, [first, second])


def test_merge_rejects_overlap_and_tampering(tmp_path: Path) -> None:
    first = batch(tmp_path, "first", 1000)
    second = batch(tmp_path, "second", 1050)
    with pytest.raises(ValueError, match="overlap"):
        merge(tmp_path / "merged.jsonl", [first, second])
    (second / "combined.jsonl").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        merge(tmp_path / "merged.jsonl", [first, second])
