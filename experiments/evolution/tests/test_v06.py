"""Deterministic v0.6 curriculum, masking, evaluation and gate checks."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.common import TINY
from src.dataset_verifier import read_split
from src.student_adapter import load_tokenizer, validate_checkpoint, encode_rows
from src.v06_data import build, render, verify
from src.v06_eval import references, summarize
from src.v06_teacher import verify as verify_teacher
from src.v06_train import sample_plan, train
from src.v06_run import decision
from src.v06_question_probe import swapped_question


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    folder = tmp_path / "v06"
    build(folder, train_rows=100, evaluation_rows=20, train_seed=909, evaluation_seed=1909)
    return folder


def test_paired_fact_swap_and_balancing(dataset: Path) -> None:
    audit = verify(dataset)
    assert audit["splits"]["train"]["pairs"] == 40
    rows = read_split(dataset, "train")
    assert sum(row["level"] == 4 for row in rows) == 20
    pair = rows[:2]
    assert pair[0]["pair_id"] == pair[1]["pair_id"]
    assert pair[0]["question"] == pair[1]["question"]
    assert pair[0]["answer"] != pair[1]["answer"]
    assert {k for k in pair[0]["facts"] if pair[0]["facts"][k] != pair[1]["facts"][k]} == {"color"}
    counts = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))["splits"]["train"]["answer_distribution"]
    answerable = [count for key, count in counts.items() if key not in ("unknown", "tidak diketahui")]
    assert max(answerable) - min(answerable) <= 10


def test_split_leak_and_answer_rule(dataset: Path) -> None:
    row = read_split(dataset, "validation")[0]
    assert render(row["facts"], row["language"], row["level"], row["template"]) == (
        row["context"], row["question"], row["answer"])
    train_file = dataset / "train.jsonl"
    train_file.write_text(train_file.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Hash changed"):
        verify(dataset)


def test_question_target_distractor_and_reference(dataset: Path) -> None:
    rows = read_split(dataset, "test_distractor")
    answerable = [row for row in rows if row["level"] != 4]
    assert all(row["facts"]["color"] != row["facts"]["other_color"] for row in answerable)
    assert all(row["facts"]["person"] in row["question"] for row in answerable)
    assert all(row["answer"] in references(row).values() for row in answerable)
    for row in answerable[:2]:
        swapped, expected = swapped_question(row)
        assert row["facts"]["other"] in swapped
        assert expected != row["answer"]


def test_bilingual_tokenizer_and_answer_mask(dataset: Path) -> None:
    checkpoint = TINY / "results/runs/v03-miracl-5m-20261012/step_000403.pt"
    manifest = TINY / "data/processed/v03_miracl_20190201_20261012_c/manifest.json"
    checked = validate_checkpoint(checkpoint, manifest)
    tokenizer = load_tokenizer(manifest.parent / checked["manifest"]["tokenizer_path"],
                               8192, checked["manifest"]["tokenizer_sha256"])
    for language in ("en", "id"):
        row = next(row for row in read_split(dataset, "train") if row["language"] == language)
        tokens, labels = encode_rows([row], tokenizer, 256)[0]
        assert len(tokens) == len(labels) <= 256
        assert (labels == -100).sum() > 0
        assert (labels != -100).sum() > 0
        assert tokenizer.decode(tokenizer.encode(row["context"], add_special_tokens=False).ids) == row["context"]


def test_teacher_quarantine_and_budget(dataset: Path, tmp_path: Path) -> None:
    base = read_split(dataset, "train")[0]
    target = {"language": base["language"], "level": base["level"], "facts": base["facts"],
              "template": 1, "context": "false", "question": "false", "answer": "false"}
    assert verify_teacher(json.dumps(target), base, set())[1] == "unverified_paraphrase_quarantine"
    with pytest.raises(ValueError, match="approved bounds"):
        train(source=tmp_path / "none", foundation=tmp_path / "none", dataset=dataset,
              run_dir=tmp_path / "arm", arm="task_only", steps=1, max_seconds=901)


def test_deterministic_plan_and_counterfactual_scoring(dataset: Path) -> None:
    rows = read_split(dataset, "train")
    assert sample_plan(rows, 4, 16, 606) == sample_plan(rows, 4, 16, 606)
    pair = read_split(dataset, "validation")[:2]
    predictions = [{"id": row["id"], "split": "validation", "language": row["language"],
                    "level": row["level"], "pair_id": row["pair_id"],
                    "normalized_correct": index == 0, "exact_correct": False,
                    "empty": False, "invalid": False, "predicted_unknown": False,
                    "normalized_output": pair[0]["answer"],
                    "references": {key: False for key in ("always_unknown", "most_common", "first_attribute", "last_attribute", "lexical")}}
                   for index, row in enumerate(pair)]
    scored = summarize(predictions)
    assert scored["validation_pairs"]["paired_accuracy"] == 0
    assert scored["validation_pairs"]["changed_answer"] == 0


def test_reject_answer_prior_even_when_overall_rises() -> None:
    from src.common import ROOT, read_yaml
    gates = read_yaml(ROOT / "configs/v06_promotion.yaml")
    baseline = {"summary": {"validation": {"accuracy": 0}},
                "prose": {"en": {"loss": 6.3}, "id": {"loss": 6.6}}}
    candidate = {"summary": {"validation": {"accuracy": 0.3, "n": 100,
                                          "references": {"always_unknown": 20, "last_attribute": 60}},
                             "validation_answerable": {"accuracy": 0.125, "n": 80, "unknown_predictions": 60},
                             "validation_pairs": {"paired_accuracy": 0}},
                 "prose": {"en": {"loss": 6.3}, "id": {"loss": 6.6}}}
    confirmation = {"summary": {"confirmation": {"accuracy": 0.3},
                                "confirmation_pairs": {"paired_accuracy": 0}}}
    outcome = decision(baseline, candidate, confirmation,
                       {"status": "complete", "peak_rss_bytes": 800000000}, gates,
                       integrity=True, regressions=True)
    assert outcome["decision"] == "rejected"
    assert not outcome["checks"]["not_unknown_prior"]
    assert not outcome["checks"]["validation_pair"]
