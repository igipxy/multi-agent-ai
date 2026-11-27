"""Invariants for frozen contextual data, scoring, and masked answer loss."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.context_v04 import build, load_split, prompt
from src.evaluate_context_v04 import normalize, score
from src.instruction_data import encode_assistant_only
from src.tokenizer import train_tokenizer
from src.train_context_v04 import batch, encode_rows


def test_frozen_splits_and_reservations(tmp_path: Path) -> None:
    folder = tmp_path / "frozen"
    manifest = build(folder)
    assert manifest["splits"]["train"]["count"] == 1200
    rows = {split: load_split(folder, split) for split in manifest["splits"]}
    assert all(not row["heldout_pair"] for row in rows["train"])
    assert any(row["heldout_pair"] for row in rows["test_combinations"])
    assert all(int(fact.split(":")[1]) != int(fact.split(":")[2])
               for row in rows["train"] for fact in row["scenario"])
    assert any(row["heldout_pair"] for row in rows["test_combinations"]
               if row["task"] == "color")
    assert {row["template"] for row in rows["train"]} == {0, 1}
    assert {row["template"] for row in rows["test_templates"]} == {2, 3}
    assert not any(name in row["context"] for row in rows["train"] for name in ("Maya", "Nino", "Omar", "Putri"))
    assert all(row["language"] in {"en", "id"} for group in rows.values() for row in group)
    seen = set()
    seen_contexts = set()
    seen_scenarios = set()
    for group in rows.values():
        for row in group:
            key = (row["context"], row["question"])
            assert key not in seen
            seen.add(key)
            assert row["context"] not in seen_contexts
            seen_contexts.add(row["context"])
            scenario = tuple(row["scenario"])
            assert scenario not in seen_scenarios
            seen_scenarios.add(scenario)
    with pytest.raises(FileExistsError):
        build(folder)
    (folder / "test_id.jsonl").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_split(folder, "test_id")


def test_scoring_does_not_accept_copied_passage() -> None:
    assert score("red", "red")["exact"]
    assert score(" Red.\nmore", "red")["normalized"]
    assert not score("The red cup belongs to Ari.", "red")["normalized"]
    assert not score("red red red", "red")["normalized"]
    assert score("red red red", "red")["repeated"]
    assert normalize("<|endofdoc|>") == ""


def test_answer_only_mask_and_prompt_match(tmp_path: Path) -> None:
    tokenizer = train_tokenizer(["Context: Ari has a red cup. Question: What color is the cup? Answer: red\n"
                                 "merah biru buku cangkir"], tmp_path / "tokenizer.json", 300)
    row = {"context": "Ari has a red cup.", "question": "What color is the cup?", "answer": "red"}
    encoded = encode_rows([row], tokenizer, 128)[0]
    x, y = encoded
    assert len(x) == len(y)
    assert (y != -100).sum() > 1  # answer and end-of-document
    assert (y == -100).sum() > 1
    assert tokenizer.encode(prompt(row), add_special_tokens=False).ids == x.tolist()[:-(len(tokenizer.encode("red", add_special_tokens=False).ids))]
    xb, yb = batch([encoded], np.array([0, 0]))
    assert xb.shape == yb.shape and xb.shape[0] == 2
