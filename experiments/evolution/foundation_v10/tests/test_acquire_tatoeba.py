"""Tatoeba acquisition and attribution tests never contact the network."""
from __future__ import annotations

import bz2
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest

from experiments.evolution.foundation_v10.src.acquire_tatoeba import (
    EXPORT_URL, acquire, build_documents, classify_genre, parse_export,
)


class FakeResponse:
    url = EXPORT_URL
    headers = {"Last-Modified": "Sat, 10 Oct 2026 06:29:00 GMT"}

    def __init__(self, payload: bytes):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, limit: int) -> bytes:
        return self.payload[:limit]


def payload() -> bytes:
    lines = [
        "1\tind\tApa kabar hari ini?\talice\t2018-01-01 00:00:00\t2018-01-01 00:00:00",
        "2\tind\tSaya pergi ke pasar bersama ibu.\talice\t2019-01-01 00:00:00\t2019-01-01 00:00:00",
        "3\tind\tKalimat baru.\tbob\t2021-01-01 00:00:00\t2021-01-01 00:00:00",
        "4\tind\tTanpa nama.\t\t2017-01-01 00:00:00\t2017-01-01 00:00:00",
    ]
    return bz2.compress(("\n".join(lines) + "\n").encode())


def test_parse_cutoff_genre_and_work_rights() -> None:
    rows, rejected = parse_export(payload(), cutoff=date(2019, 12, 31), max_sentences=10)
    assert len(rows) == 2
    assert rejected == {"after_human_authorship_cutoff": 1, "missing_attribution": 1}
    assert classify_genre(rows[0]["text"]) == "conversation"
    documents = build_documents(rows, target_characters=1000)
    assert len(documents) == 1
    assert documents[0]["group_id"] == "tatoeba:contributor:alice"
    assert documents[0]["work_rights"]["sentence_ids"] == [1, 2]


def test_bounded_acquisition_is_atomic_and_attributed(tmp_path: Path) -> None:
    output = tmp_path / "tatoeba.jsonl"
    with patch("urllib.request.urlopen", return_value=FakeResponse(payload())):
        manifest = acquire(output, max_bytes=100_000, max_sentences=10)
    assert manifest["accepted_sentences"] == 2
    assert manifest["contributors"] == ["alice"]
    assert output.exists() and output.with_suffix(".manifest.json").exists()
    with pytest.raises(FileExistsError):
        acquire(output, max_bytes=100_000, max_sentences=10)


def test_invalid_archive_is_rejected() -> None:
    with pytest.raises(ValueError, match="bzip2"):
        parse_export(b"not-bzip2", cutoff=date(2019, 12, 31), max_sentences=10)
