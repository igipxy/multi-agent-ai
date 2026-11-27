"""A rate-limited acquisition can resume without refetching completed slices."""
from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

from experiments.evolution.foundation_v10.src.acquire_chunks import collect
from experiments.tinylm.src.tokenizer import file_sha256


def fake_acquire(path: Path, *, rows_per_language: int, start_offset: int, **_kwargs) -> dict:
    path.write_text(json.dumps({"offset": start_offset}) + "\n", encoding="utf-8")
    record = {"start_offset": start_offset,
              "requested_rows_per_language": rows_per_language,
              "remote_bytes": 100, "output_sha256": file_sha256(path),
              "accepted_raw_rows": {"en": rows_per_language, "id": rows_per_language}}
    path.with_suffix(".manifest.json").write_text(json.dumps(record), encoding="utf-8")
    return record


def test_collection_resumes_after_rate_limit(tmp_path: Path) -> None:
    error = urllib.error.HTTPError("https://example.org", 429, "rate limit", {}, None)
    calls = 0
    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise error
        return fake_acquire(*args, **kwargs)
    with patch("experiments.evolution.foundation_v10.src.acquire_chunks.acquire",
               side_effect=interrupted):
        with pytest.raises(urllib.error.HTTPError):
            collect(tmp_path, start_offset=1000, rows_per_language=200,
                    max_response_bytes=2_000)
    assert (tmp_path / "rows_00001000_100.jsonl").exists()
    with patch("experiments.evolution.foundation_v10.src.acquire_chunks.acquire",
               side_effect=fake_acquire) as loader:
        result = collect(tmp_path, start_offset=1000, rows_per_language=200,
                         max_response_bytes=2_000)
    assert loader.call_count == 1
    assert result["actual_response_bytes"] == 200
    assert len((tmp_path / "combined.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    with pytest.raises(FileExistsError):
        collect(tmp_path, start_offset=1000, rows_per_language=200)


def test_collection_rejects_changed_slice(tmp_path: Path) -> None:
    calls = 0
    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("stop")
        return fake_acquire(*args, **kwargs)
    with patch("experiments.evolution.foundation_v10.src.acquire_chunks.acquire",
               side_effect=interrupted):
        with pytest.raises(RuntimeError):
            collect(tmp_path, start_offset=1000, rows_per_language=200)
    (tmp_path / "rows_00001000_100.jsonl").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        collect(tmp_path, start_offset=1000, rows_per_language=200)


def test_interrupted_page_is_quarantined_then_refetched(tmp_path: Path) -> None:
    orphan = tmp_path / "rows_00001000_100.jsonl"
    orphan.write_text("incomplete", encoding="utf-8")
    with patch("experiments.evolution.foundation_v10.src.acquire_chunks.acquire",
               side_effect=fake_acquire) as loader:
        result = collect(tmp_path, start_offset=1000, rows_per_language=100)
    assert loader.call_count == 1
    assert (tmp_path / "rows_00001000_100.jsonl.interrupted").read_text() == "incomplete"
    assert result["parts"][0]["rows"] == {"en": 100, "id": 100}
