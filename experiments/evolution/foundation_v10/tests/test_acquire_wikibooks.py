"""Wikibooks acquisition tests never contact Wikimedia."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from experiments.evolution.foundation_v10.src.acquire_wikibooks import acquire, freeze_completed_pages, plain_paragraphs


def test_paragraph_cleanup() -> None:
    assert plain_paragraphs("<div><p>Hello <b>world</b>.</p><p>Apa kabar?</p></div>") == "Hello world.\n\nApa kabar?"


def test_acquire_resume_and_corruption(tmp_path: Path) -> None:
    def fake_api(language: str, params: dict, **_kwargs):
        if params["action"] == "query":
            payload = {"query": {"pages": {"1": {"pageid": 1 if language == "en" else 2,
                                                   "title": "Sample"}}}}
        else:
            payload = {"parse": {"revid": 123, "text": {"*": "<p>" + ("A simple educational sentence. " * 20) + "</p>"}}}
        return payload, 100, "0" * 64
    with patch("experiments.evolution.foundation_v10.src.acquire_wikibooks.CATEGORIES",
               {"en": ("Category:One",), "id": ("Kategori:Satu",)}), \
         patch("experiments.evolution.foundation_v10.src.acquire_wikibooks.api_request", side_effect=fake_api), \
         patch("time.sleep"):
        record = acquire(tmp_path, max_pages_per_language=1)
    assert record["accepted"] == 2
    assert record["remote_bytes"] == 400
    lines = (tmp_path / "combined.jsonl").read_text(encoding="utf-8").splitlines()
    assert {json.loads(line)["language"] for line in lines} == {"en", "id"}
    partial = freeze_completed_pages(tmp_path, tmp_path / "partial.jsonl")
    assert partial["accepted"] == 2
    with pytest.raises(FileExistsError):
        acquire(tmp_path, max_pages_per_language=1)
    (tmp_path / "en_1.json").write_text("{}", encoding="utf-8")
    (tmp_path / "combined.jsonl").unlink()
    with pytest.raises((KeyError, ValueError)):
        acquire(tmp_path, max_pages_per_language=1)
