"""Integrity checks for the immutable v0.10 local corpus and future versions."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.evolution.foundation_v10.src.corpus import (
    ROOT, deduplicate, encoding_problem, prepare, split_groups, validate_sources, verify,
)
from experiments.tinylm.src.tokenizer import load_tokenizer, roundtrip


def row(text: str, group: str = "g1") -> dict:
    return {"language": "en", "source_id": "miracl_2019_wikipedia",
            "group_id": group, "document_id": group, "genre": "narrative", "text": text}


def test_encoding_filter_preserves_questions() -> None:
    assert not encoding_problem("Why is the sky blue? What changed?")
    assert encoding_problem("A broken \ufffd character")
    assert encoding_problem("Hidden\x01control")


def test_exact_deduplication() -> None:
    text = ("The child walked home with her family and spoke about the garden. " * 5)
    accepted, rejected = deduplicate(iter([row(text), row(text, "g2")]))
    assert len(accepted) == 1
    assert rejected["exact_duplicate"] == 1


def test_multiple_extra_inputs_are_all_streamed(tmp_path: Path) -> None:
    from experiments.evolution.foundation_v10.src.corpus import source_rows
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    sample = {"language": "id", "source_id": "example", "group_id": "g",
              "document_id": "d", "genre": "conversation", "text": "teks"}
    first.write_text(json.dumps(sample) + "\n", encoding="utf-8")
    second.write_text(json.dumps({**sample, "document_id": "d2"}) + "\n", encoding="utf-8")
    # Missing base paths fail only after their turn; verify both extras directly
    # through a minimal stand-in base corpus.
    miracl = tmp_path / "miracl.jsonl"
    miracl.write_text(json.dumps({"language": "id", "qid": "q", "pageid": 1,
                                  "source_url": "https://example.org", "text": "base"}) + "\n",
                      encoding="utf-8")
    books = tmp_path / "books"
    books.mkdir()
    for filename in ("alice_11.txt", "aesop_21.txt", "oz_55.txt", "peter_rabbit_14838.txt"):
        (books / filename).write_text("*** START OF THE PROJECT GUTENBERG EBOOK X ***\nbody\n*** END OF THE PROJECT GUTENBERG EBOOK X ***", encoding="utf-8")
    streamed = list(source_rows(miracl, books, [first, second]))
    assert [item["document_id"] for item in streamed[-2:]] == ["d", "d2"]


def test_group_split_never_crosses_partitions() -> None:
    rows = [row("text " * 50, f"g{i}") for i in range(80)]
    rows += [row("other " * 50, f"g{i}") for i in range(80)]
    for item in rows[80:]:
        item["language"] = "id"
    parts = split_groups(rows, seed=1010)
    memberships = {item["group_id"]: split for split, part in parts.items() for item in part}
    assert all(memberships[item["group_id"]] == split for split, part in parts.items() for item in part)


def test_narrative_books_have_separate_train_validation_test_groups() -> None:
    rows = [row("English " * 60, f"en{i}") for i in range(80)]
    rows += [{**row("Indonesian " * 60, f"id{i}"), "language": "id"} for i in range(80)]
    for number, size in enumerate((100, 200, 300, 400)):
        rows.append({**row("story " * size, f"book{number}"), "source_id": "gutenberg_english"})
    parts = split_groups(rows, seed=1010, holdout_narrative_books=True)
    book_groups = {split: {item["group_id"] for item in part if item["source_id"] == "gutenberg_english"}
                   for split, part in parts.items()}
    assert all(book_groups.values())
    assert len(book_groups["validation"]) == len(book_groups["test"]) == 1
    assert book_groups["train"].isdisjoint(book_groups["validation"] | book_groups["test"])


def test_source_registry_requires_licensing(tmp_path: Path) -> None:
    source = tmp_path / "sources.json"
    source.write_text(json.dumps({"bad": {"url": "https://example.org"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete provenance"):
        validate_sources(source, {"bad"})


def test_versioned_source_registry_is_recorded_without_mutating_default(tmp_path: Path) -> None:
    # Full preparation is intentionally not run here; this checks the registry
    # contract used by v0.10c while historical manifests keep their old default.
    registry = ROOT / "configs/sources_v10c.json"
    sources = validate_sources(registry, {"tatoeba_indonesian_pre2020"})
    assert sources["tatoeba_indonesian_pre2020"]["dataset_license"].startswith("Creative Commons")


def test_existing_local_corpus_hashes_and_unicode() -> None:
    path = ROOT / "datasets/local-a/manifest.json"
    manifest = verify(path)
    tokenizer = load_tokenizer(path.parent / manifest["tokenizer_path"], 8192,
                               manifest["tokenizer_sha256"])
    for sample in ("Hello? Café ☕", "Selamat pagi! Anak itu membawa tas merah. 🌿", ""):
        assert roundtrip(tokenizer, sample) == sample
    assert manifest["unique_train_tokens"] == sum(
        manifest["language_stats"]["train"][language]["tokens"] for language in ("en", "id"))
    assert set(manifest["split_group_ids"]["train"]).isdisjoint(
        manifest["split_group_ids"]["test"])


def test_versioned_probe_corpus_uses_distinct_tokenizer() -> None:
    probe = ROOT / "datasets/local-b-probe-20261019/manifest.json"
    if not probe.exists():
        pytest.skip("Versioned live corpus probe not present")
    newer = verify(probe)
    older = verify(ROOT / "datasets/local-a/manifest.json")
    assert newer["tokenizer_sha256"] != older["tokenizer_sha256"]
    assert newer["unique_train_tokens"] > older["unique_train_tokens"]
    assert newer["unique_train_tokens"] == sum(
        newer["language_stats"]["train"][lang]["tokens"] for lang in ("en", "id"))


def test_v10b_whole_book_holdout_and_unicode() -> None:
    path = ROOT / "datasets/local-e-book-holdout-20261019/manifest.json"
    if not path.exists():
        pytest.skip("Versioned v0.10b corpus is not installed")
    manifest = verify(path)
    assert manifest["holdout_narrative_books"] is True
    assert manifest["unique_train_tokens"] >= 1_000_000
    tokenizer = load_tokenizer(path.parent / "tokenizer.json", 8192,
                               manifest["tokenizer_sha256"])
    for sample in ("Hello, apa kabar? 🌿", "  Tas biru — red bag!\n", ""):
        assert roundtrip(tokenizer, sample) == sample
    assert all(set(manifest["split_group_ids"][left]).isdisjoint(manifest["split_group_ids"][right])
               for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")))
