from __future__ import annotations

import hashlib
import io
import json
import urllib.error
from pathlib import Path

import pytest

from experiments.evolution.foundation_v10.v10d.acquire import download, wikimedia_query
from experiments.evolution.foundation_v10.v10d.ingest import (clean_text, extract_wikisource,
    quality_reason, validate_rights, passage_index)
from experiments.evolution.foundation_v10.v10d.audit import OLD, NEW, audit
from experiments.evolution.foundation_v10.v10d.mixtures import make
from experiments.evolution.foundation_v10.v10d.extract_rendered import extract
from experiments.evolution.foundation_v10.v10d.mixtures_substitute import make as substitute_mixtures
from experiments.tinylm.src.tokenizer import load_tokenizer, roundtrip


class Response:
    def __init__(self, data: bytes, status=200, headers=None):
        self.data, self.status, self.headers = io.BytesIO(data), status, headers or {}
    def __enter__(self): return self
    def __exit__(self, *_): return None
    def read(self, size): return self.data.read(size)


def test_work_rights_mandatory():
    with pytest.raises(ValueError): validate_rights({"approved": True})


def test_work_rights_complete():
    record = {key: "evidence" for key in ("work_id", "title", "author", "publication_year",
        "edition", "rights_basis", "rights_url", "source_url", "attribution", "license", "reviewer")}
    record.update(rights_url="https://example.org/rights", approved=True)
    validate_rights(record)


def test_api_extraction_and_markup():
    raw = json.dumps({"query": {"pages": [{"title": "Karya/Bab 1", "revisions":
        [{"revid": 123, "slots": {"main": {"content": "Halo [[dunia|semua]]."}}}]}]}}).encode()
    title, body, revision = extract_wikisource(raw)
    assert (title, revision) == ("Karya/Bab 1", 123)
    assert clean_text(body) == "Halo semua."


def test_scan_transclusion_requires_rendering():
    assert clean_text('{{header|title=Test}}<pages index="scan.pdf" from=1 to=2 />') == ""
    html = ('<div id="headerContainer"><p>Do not import navigation.</p></div>'
            '<div class="prp-pages-output"><span class="pagenum"><span>7</span></span>'
            '<p>Cerita dimulai.</p><p>Si Djamin berkata, <i>halo</i>.</p>'
            '<style>.hidden {color:red}</style><p>Mereka pulang.</p></div>')
    assert extract(html) == "Cerita dimulai.\n\nSi Djamin berkata, halo.\n\nMereka pulang."
    with pytest.raises(ValueError, match="incomplete"):
        extract("<div class='prp-pages-output'><p>Only one.</p></div>")


def test_substitute_cumulative_budget_and_frozen_splits():
    root = Path(__file__).resolve().parents[2]
    acquired = json.loads((root / "v10d/rendered-djamin-20261019.manifest.json").read_text(encoding="utf-8"))
    assert acquired["cumulative_requests"] <= 40
    assert acquired["cumulative_bytes"] <= 10_000_000
    old = json.loads((root / "datasets/local-v10c-tatoeba-fullbase-20261019/manifest.json").read_text(encoding="utf-8"))
    new = json.loads((root / "datasets/local-v10d-djamin-scan-v2-20261019/manifest.json").read_text(encoding="utf-8"))
    assert old["tokenizer_sha256"] != new["tokenizer_sha256"]
    for split in ("validation", "test"):
        assert old["split_jsonl_sha256"][split] == new["split_jsonl_sha256"][split]


def test_substitute_mixture_keeps_tokenizers_separate():
    variants = substitute_mixtures()["variants"]
    assert variants["A_v10c_baseline"]["tokenizer_sha256"] != variants["B_v10d_scan_narrative"]["tokenizer_sha256"]
    assert variants["B_v10d_scan_narrative"]["repeat_factor"] == 1


def test_nested_header_removed_without_losing_story():
    raw = "{{header\n | title = {{PAGENAME}}\n | author = Someone\n}}\n\nCerita dimulai."
    assert clean_text(raw) == "Cerita dimulai."
    assert quality_reason("| author = Someone\n" + "cerita panjang " * 40) == "template_residue"


def test_quality_rejects_corruption_and_repetition():
    assert quality_reason("salah \ufffd teks") == "invalid_unicode"
    assert quality_reason("abc " * 100) == "repetition"


def test_url_allowlist_and_revision():
    url = wikimedia_query("Azab dan Sengsara/Bab 1", revision=123)
    assert "rvstartid=123" in url
    with pytest.raises(ValueError): download("https://example.com/a", Path("not-used"), max_bytes=100)


def test_download_resume_and_hash(tmp_path):
    destination = tmp_path / "chapter.json"
    destination.with_name(destination.name + ".part").write_bytes(b"abc")
    def opener(request, timeout):
        assert request.headers["Range"] == "bytes=3-"
        return Response(b"def", 206, {"Content-Range": "bytes 3-5/6"})
    result = download(wikimedia_query("A"), destination, max_bytes=100,
                      expected_sha256=hashlib.sha256(b"abcdef").hexdigest(), opener=opener)
    assert result["bytes"] == 6 and destination.read_bytes() == b"abcdef"
    assert download(wikimedia_query("A"), destination, max_bytes=100,
                    expected_sha256=result["sha256"])["status"] == "verified_existing"


def test_retry_after_429(tmp_path):
    calls, sleeps = [], []
    def opener(request, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError(request.full_url, 429, "rate limited",
                                         {"Retry-After": "2"}, None)
        return Response(b"ok")
    result = download(wikimedia_query("A"), tmp_path / "a.json", max_bytes=100,
                      opener=opener, sleeper=sleeps.append)
    assert result["bytes"] == 2 and sleeps == [2]


def test_hash_failure_preserves_partial(tmp_path):
    target = tmp_path / "a.json"
    with pytest.raises(ValueError, match="SHA-256"):
        download(wikimedia_query("A"), target, max_bytes=100,
                 expected_sha256="0" * 64, opener=lambda *_args, **_kw: Response(b"bad"))
    assert not target.exists() and target.with_name("a.json.part").exists()


def test_passage_boundaries():
    paragraph = "Kisah ini dimulai pada pagi hari ketika mereka pergi ke pasar. " * 4
    assert list(passage_index(paragraph + "\n\npendek")) == [paragraph.strip()]


def test_actual_corpus_preserves_prior_splits_and_counts():
    if not NEW.exists(): pytest.skip("Approved corpus slice not yet acquired")
    result = audit()
    assert result["added_train_documents"] == 9
    assert result["frozen_tokenizer_delta"] == result["added_train_tokens_under_frozen_v10c_tokenizer"]
    assert result["split_comparison"]["validation"]["added_documents"] == 0
    assert result["split_comparison"]["test"]["added_documents"] == 0


def test_actual_bilingual_tokenizer_roundtrips():
    if not NEW.exists(): pytest.skip("Approved corpus slice not yet acquired")
    for folder in (OLD, NEW):
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        tokenizer = load_tokenizer(folder / "tokenizer.json", 8192, manifest["tokenizer_sha256"])
        for sample in ("Mereka pergi ke pasar. 🌿", "The child walked home. Café"):
            assert roundtrip(tokenizer, sample) == sample


def test_quarantined_source_cannot_be_reapproved_implicitly():
    rights = json.loads((NEW.parents[1] / "v10d/rights_review.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="approval"):
        validate_rights(rights[0])
    if NEW.exists():
        assert make()["variants"]["B_v10d"]["eligible_for_training"] is False
