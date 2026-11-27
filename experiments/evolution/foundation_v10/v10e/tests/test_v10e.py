from __future__ import annotations

import hashlib
import io
import json
import urllib.error

import pytest

from experiments.evolution.foundation_v10.v10e.protocol import check_overlap, freeze, verify_frozen
from experiments.evolution.foundation_v10.v10e.storyweaver import fetch_public, parse_reader


def record(family, split, words):
    return {"work_id": family, "family_id": family, "title": family,
            "author": "Named Author", "source_url": "https://storyweaver.org.in/en/stories/test",
            "license": "CC BY 4.0", "rights_url": "https://storyweaver.org.in/en/open-content",
            "attribution": "Full title, author, translator and publisher",
            "rights_reviewed": True, "language": "id", "era": "contemporary",
            "split": split, "text": " ".join(words)}


def test_family_cannot_cross_splits():
    a = record("family-a", "train", ["Ini", "adalah", "cerita"] * 30)
    b = record("family-a", "narrative_validation", ["Dia", "membawa", "buku"] * 30)
    with pytest.raises(ValueError, match="family crosses"):
        check_overlap([a, b], [])


def test_related_edition_cannot_enter_from_frozen_corpus():
    row = record("work:historical", "train", ["Cerita", "baru", "dibuka"] * 30)
    with pytest.raises(ValueError, match="family overlaps"):
        check_overlap([row], [{"group_id": "work:historical", "text": "Kisah lama."}])


def test_near_duplicate_family_rejected():
    a = record("family-a", "train", [f"kalimat{i}" for i in range(40)])
    b = record("family-b", "narrative_validation", [f"kalimat{i}" for i in range(39)] + ["lain"])
    with pytest.raises(ValueError, match="near overlap"):
        check_overlap([a, b], [])


def test_rights_are_mandatory():
    a = record("family-a", "train", ["cerita", "yang", "panjang"] * 30)
    a["rights_reviewed"] = False
    with pytest.raises(ValueError, match="rights"):
        check_overlap([a], [])


def test_frozen_partitions_and_tamper_detection(tmp_path):
    class Tokens:
        def encode(self, text):
            return type("Result", (), {"ids": list(range(len(text.split())))})()
    rows = [record("a", "train", ["satu", "dua", "tiga"] * 30),
            record("b", "narrative_validation", ["burung", "terbang", "tinggi"] * 30),
            record("c", "narrative_confirmation", ["anak", "membaca", "buku"] * 30)]
    output = tmp_path / "v10e-frozen"
    frozen = freeze(rows, [], output, Tokens(), "a" * 64)
    assert verify_frozen(output) == frozen
    with pytest.raises(FileExistsError):
        freeze(rows, [], output, Tokens(), "a" * 64)
    with (output / "narrative_confirmation.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("tamper\n")
    with pytest.raises(ValueError, match="changed"):
        verify_frozen(output)


def test_reader_extracts_story_only():
    payload = {"ok": True, "data": {"language": "Bahasa Indonesia", "slug": "one",
               "isTranslation": True, "pages": [
                   {"pageType": "StoryPage", "html": "<div><p>Rina pergi ke sekolah dan melihat seekor burung.</p></div>"},
                   {"pageType": "StoryPage", "html": "<p>Ia berbicara dengan temannya sepanjang perjalanan pulang.</p>"},
                   {"pageType": "BackInnerCoverPage", "html": "<p>License text excluded from training.</p>"}]}}
    result = parse_reader(json.dumps(payload).encode())
    assert "License text" not in result["text"]
    assert "Rina" in result["text"] and not result["rights_reviewed"]


class Response:
    def __init__(self, data):
        self.data = io.BytesIO(data)
        self.url = "https://storyweaver.org.in/api/v1/books-search?page=1"
    def __enter__(self): return self
    def __exit__(self, *_): return None
    def read(self, count): return self.data.read(count)


def test_bounded_fetch_resume_and_hash(tmp_path):
    budget = {"requests": 0, "bytes": 0, "max_requests": 2, "max_bytes": 100}
    path = tmp_path / "catalog.json"
    calls = []
    def opener(_request, timeout):
        calls.append(timeout)
        return Response(b"data")
    first = fetch_public("https://storyweaver.org.in/api/v1/books-search?page=1", path,
                         budget=budget, opener=opener)
    second = fetch_public("https://storyweaver.org.in/api/v1/books-search?page=1", path,
                          budget=budget, opener=opener, expected_sha256=first["sha256"])
    assert first["sha256"] == hashlib.sha256(b"data").hexdigest()
    assert second["status"] == "verified_existing" and len(calls) == 1
    assert budget["requests"] == 1 and budget["bytes"] == 4


def test_http_429_respects_retry_after(tmp_path):
    budget = {"requests": 0, "bytes": 0, "max_requests": 2, "max_bytes": 100}
    sleeps = []
    def opener(_request, timeout):
        if budget["requests"] == 1:
            raise urllib.error.HTTPError("https://storyweaver.org.in/api/v1/books-search", 429,
                                         "rate limit", {"Retry-After": "3"}, None)
        return Response(b"ok")
    fetch_public("https://storyweaver.org.in/api/v1/books-search?page=1", tmp_path / "a",
                 budget=budget, opener=opener, sleeper=sleeps.append)
    assert sleeps == [3] and budget["requests"] == 2


def test_access_denial_pauses(tmp_path):
    budget = {"requests": 0, "bytes": 0, "max_requests": 2, "max_bytes": 100}
    def opener(_request, timeout):
        raise urllib.error.HTTPError("https://storyweaver.org.in/api/v1/stories/x/read", 401,
                                     "auth", {}, None)
    with pytest.raises(PermissionError, match="paused"):
        fetch_public("https://storyweaver.org.in/api/v1/stories/x/read", tmp_path / "a",
                     budget=budget, opener=opener)
    assert budget["requests"] == 1


def test_external_host_blocked(tmp_path):
    budget = {"requests": 0, "bytes": 0, "max_requests": 2, "max_bytes": 100}
    with pytest.raises(ValueError, match="StoryWeaver"):
        fetch_public("https://evil.example/api/v1/books-search", tmp_path / "x", budget=budget)
