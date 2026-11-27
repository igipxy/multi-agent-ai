from __future__ import annotations

import hashlib
import io
import json
import urllib.error

import pytest

from experiments.evolution.foundation_v10.src.corpus import verify
from experiments.evolution.foundation_v10.v10e.integrate import OUTPUT, SPLITS
from experiments.evolution.foundation_v10.v10e.acquire_letsread import verify_or_acquire_final
from experiments.evolution.foundation_v10.v10e.letsread import (
    CATALOG, book_url, catalog_candidates, fetch_public, preview_summary,
)
from experiments.evolution.foundation_v10.v10e.protocol import verify_frozen
from experiments.evolution.foundation_v10.v10e.review_letsread import extract_story, reviewed_record


class Response:
    def __init__(self, data: bytes, url: str = CATALOG):
        self._data = io.BytesIO(data)
        self.url = url

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def read(self, count: int):
        return self._data.read(count)


def budget(tmp_path):
    path = tmp_path / "budget.json"
    path.write_text(json.dumps({"requests": 0, "bytes": 0,
                                "max_requests": 3, "max_bytes": 1000}), encoding="utf-8")
    return path


def test_catalog_filters_noncommercial_and_uses_master_family():
    payload = {"other": [
        {"id": "417ce9d1-4869-4005-af1d-1ec4f1bf6581", "name": "A", "license": "CC-BY-4.0",
         "masterBookId": "bc3634c4-cea0-4378-9a09-f1ddd39338e0"},
        {"id": "f76fb90d-5e15-4880-b933-01f93cfabb7f", "name": "B",
         "license": "CC-BY-NC-ND-4.0", "masterBookId": "8652488e-c9b3-4df1-95d9-0c45058324de"}]}
    candidates = catalog_candidates(json.dumps(payload).encode())
    assert len(candidates) == 1
    assert book_url(candidates[0]["family_id"]).endswith("bc3634c4-cea0-4378-9a09-f1ddd39338e0")


def test_bounded_resume_and_hash(tmp_path):
    path = budget(tmp_path)
    destination = tmp_path / "catalog.json"
    calls = []

    def opener(request, timeout):
        calls.append(request.full_url)
        return Response(b'{}')

    first = fetch_public(CATALOG, destination, budget_path=path, opener=opener)
    again = fetch_public(CATALOG, destination, budget_path=path, opener=opener,
                         expected_sha256=first["sha256"])
    assert again["status"] == "verified_existing" and len(calls) == 1
    assert json.loads(path.read_text())["requests"] == 1
    destination.write_text("tamper")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_public(CATALOG, destination, budget_path=path, opener=opener,
                     expected_sha256=first["sha256"])


def test_http_429_and_denial(tmp_path):
    path = budget(tmp_path)
    sleeps = []

    def rate_limited(_request, timeout):
        if json.loads(path.read_text())["requests"] == 1:
            raise urllib.error.HTTPError(CATALOG, 429, "slow", {"Retry-After": "2"}, None)
        return Response(b'{}')

    fetch_public(CATALOG, tmp_path / "catalog.json", budget_path=path,
                 opener=rate_limited, sleeper=sleeps.append)
    assert sleeps == [2]
    assert json.loads(path.read_text())["requests"] == 2

    def denied(_request, timeout):
        raise urllib.error.HTTPError(CATALOG, 401, "denied", {}, None)

    with pytest.raises(PermissionError, match="paused"):
        fetch_public(CATALOG, tmp_path / "other.json", budget_path=path, opener=denied)


def test_corrupt_and_external_download_rejected(tmp_path):
    path = budget(tmp_path)
    with pytest.raises(ValueError, match="approved"):
        fetch_public("https://outside.example/file", tmp_path / "x", budget_path=path)
    with pytest.raises(json.JSONDecodeError):
        fetch_public(CATALOG, tmp_path / "x", budget_path=path,
                     opener=lambda *_args, **_kwargs: Response(b"not JSON"))
    assert not (tmp_path / "x").exists()


def book_fixture():
    return {"id": "a", "name": "Cerita Anak", "masterBookId": "family-a",
            "languageId": "6260074016145408", "license": "CC-BY-4.0",
            "masterBookMetaData": {"license": "CC-BY-4.0"},
            "originalUrl": "https://example.org/original", "contributingUsers": ["Named Contributor"],
            "collaboratorsByRole": {"AUTHOR": [{"name": "Original Author"}],
                                    "PUBLISHER": [{"name": "Publisher"}]},
            "pages": [{"pageNum": 1, "extractedLongContentValue":
                       ("Anak itu berjalan ke sekolah bersama temannya. " * 9) + "<br/>"},
                      {"pageNum": 2, "extractedLongContentValue":
                       "Badan Pengembangan dan Pembinaan Bahasa backmatter."}]}


def test_story_boundary_strips_html_and_backmatter():
    book = book_fixture()
    text = extract_story(book, 1)
    assert "<br" not in text and "backmatter" not in text
    with pytest.raises(ValueError, match="backmatter"):
        extract_story(book, 2)


def test_rights_gate_and_attribution():
    book = book_fixture()
    decision = {"decision": "accept", "split": "train", "last_story_page": 1, "review": "checked"}
    row = reviewed_record(book, json.dumps(book).encode(), decision)
    assert "Named Contributor" in row["attribution"]
    assert row["family_id"] == "letsread:family-a"
    book["license"] = "CC-BY-NC-4.0"
    with pytest.raises(ValueError, match="CC BY"):
        reviewed_record(book, json.dumps(book).encode(), decision)


def test_actual_frozen_and_integrated_corpus():
    frozen = verify_frozen(SPLITS)
    manifest = verify(OUTPUT / "manifest.json")
    assert frozen["admitted_works"] == 11 and frozen["rejected_works"] == 1
    assert manifest["new_training_unique_tokens"] == 3577
    assert manifest["unique_train_tokens"] == 1_991_904
    assert manifest["tokenizer_sha256"] == "7053aff6a7fb8c2d6b519b871e7b0fa64f8553c888f421e0fee456e1e1f533f0"
    for split in ("narrative_validation", "narrative_confirmation"):
        held_out = [json.loads(line) for line in (SPLITS / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(held_out) == 2 and all(row["genre"] == "narrative" for row in held_out)


def test_final_archive_hashes_and_budget_are_fixed():
    slice_dir = SPLITS.parents[1] / "acquisitions" / "letsread-20261020"
    review = slice_dir / "work_review_v4.json"
    fixed = json.loads((slice_dir / "verified_downloads.json").read_text(encoding="utf-8"))["files"]
    assert len(fixed) == 14
    for name, expected in fixed.items():
        raw = (slice_dir / "raw" / name).read_bytes()
        assert len(raw) == expected["bytes"]
        assert hashlib.sha256(raw).hexdigest() == expected["sha256"]
    budget_data = json.loads((slice_dir / "budget.json").read_text(encoding="utf-8"))
    assert budget_data["requests"] <= 40 and budget_data["bytes"] <= 5_000_000
    assert len(json.loads(review.read_text(encoding="utf-8"))["works"]) == 12
    verified = verify_or_acquire_final(slice_dir, review, interval=0)
    assert all(book["status"] == "verified_existing" for book in verified["books"])
    assert verified["budget"] == budget_data
