"""Acquisition tests use mocked responses and never contact the network."""
from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

from experiments.evolution.foundation_v10.src.acquire import HOST, acquire, retry_delay


class Response:
    url = HOST + "?dataset=miracl%2Fmiracl-corpus"

    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self, _limit: int) -> bytes:
        return self.body


def payload() -> bytes:
    return json.dumps({"rows": [{"row_idx": 50000, "row": {
        "docid": "42#1", "text": "A verified passage.", "title": "Example"}}]}).encode()


def test_bounded_acquisition_and_provenance(tmp_path: Path) -> None:
    output = tmp_path / "sample.jsonl"
    with patch("urllib.request.urlopen", side_effect=[Response(payload()), Response(payload())]):
        manifest = acquire(output, rows_per_language=1, max_bytes=10_000)
    assert manifest["accepted_raw_rows"] == {"en": 1, "id": 1}
    assert manifest["api_revision_pinned"] is False
    assert len(output.read_text(encoding="utf-8").splitlines()) == 2
    assert not output.with_name(output.name + ".pending").exists()
    with pytest.raises(FileExistsError):
        acquire(output, rows_per_language=1, max_bytes=10_000)


def test_acquisition_byte_ceiling_cleans_partial(tmp_path: Path) -> None:
    output = tmp_path / "too-large.jsonl"
    with patch("urllib.request.urlopen", return_value=Response(payload() * 100)):
        with pytest.raises(ValueError, match="byte limit"):
            acquire(output, rows_per_language=1, max_bytes=1_000)
    assert not output.exists()
    assert not output.with_name(output.name + ".pending").exists()


def test_transient_errors_have_bounded_retries(tmp_path: Path) -> None:
    output = tmp_path / "rate-limit.jsonl"
    error = urllib.error.HTTPError(HOST, 429, "rate limited", {}, None)
    with patch("urllib.request.urlopen", side_effect=[error, error, error]), patch("time.sleep") as sleep:
        with pytest.raises(urllib.error.HTTPError):
            acquire(output, rows_per_language=1, max_bytes=10_000)
    assert sleep.call_count == 2
    assert not output.exists()


def test_retry_after_and_invalid_response(tmp_path: Path) -> None:
    error = urllib.error.HTTPError(HOST, 429, "rate limited", {"Retry-After": "17"}, None)
    assert retry_delay(error, 0) == 17
    output = tmp_path / "invalid.jsonl"
    malformed = Response(json.dumps({"rows": []}).encode())
    with patch("urllib.request.urlopen", return_value=malformed):
        with pytest.raises(ValueError, match="Incomplete"):
            acquire(output, rows_per_language=1, max_bytes=10_000)
    assert not output.exists()


def test_recovery_after_retry_succeeds(tmp_path: Path) -> None:
    output = tmp_path / "retry.jsonl"
    error = urllib.error.HTTPError(HOST, 429, "rate limited", {"Retry-After": "2"}, None)
    with patch("urllib.request.urlopen", side_effect=[error, Response(payload()), Response(payload())]), patch("time.sleep") as sleep:
        record = acquire(output, rows_per_language=1, max_bytes=10_000)
    assert record["accepted_raw_rows"] == {"en": 1, "id": 1}
    assert sleep.call_count >= 1


def test_long_retry_after_pauses_without_early_retry(tmp_path: Path) -> None:
    error = urllib.error.HTTPError(HOST, 429, "rate limited", {"Retry-After": "600"}, None)
    with patch("urllib.request.urlopen", side_effect=error) as loader, patch("time.sleep") as sleep:
        with pytest.raises(urllib.error.HTTPError):
            acquire(tmp_path / "paused.jsonl", rows_per_language=1, max_bytes=10_000)
    assert loader.call_count == 1
    sleep.assert_not_called()
