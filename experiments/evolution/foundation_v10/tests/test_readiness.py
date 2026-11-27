"""Offline tests of corpus readiness and sealed evaluation references."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from experiments.evolution.foundation_v10.src.readiness import freeze_evaluation


def test_freeze_keeps_test_content_sealed(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "manifest.json").write_text("{}", encoding="utf-8")
    for partition in ("validation", "test"):
        for language in ("en", "id"):
            (corpus / f"{partition}_{language}.bin").write_bytes(b"\x00\x00" * 31_000)
    output = tmp_path / "frozen.json"
    manifest = {"tokenizer_sha256": "abc", "split_jsonl_sha256": {"validation": "v", "test": "t"}}
    with patch("experiments.evolution.foundation_v10.src.readiness.verify", return_value=manifest):
        frozen = freeze_evaluation(corpus, output, validation_tokens=30_000,
                                   confirmation_tokens=30_000)
    assert frozen["tracks"]["confirmation_id"]["tokens"] == 30_000
    assert "test_id.bin" in output.read_text(encoding="utf-8")
    assert json.loads(output.read_text(encoding="utf-8")) == frozen
    with pytest.raises(FileExistsError):
        freeze_evaluation(corpus, output)


def test_freeze_rejects_short_language_track(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    for partition in ("validation", "test"):
        for language in ("en", "id"):
            (tmp_path / f"{partition}_{language}.bin").write_bytes(b"\x00\x00" * 20_000)
    manifest = {"tokenizer_sha256": "abc", "split_jsonl_sha256": {"validation": "v", "test": "t"}}
    with patch("experiments.evolution.foundation_v10.src.readiness.verify", return_value=manifest):
        with pytest.raises(ValueError, match="Insufficient"):
            freeze_evaluation(tmp_path, tmp_path / "freeze.json", validation_tokens=30_000)
