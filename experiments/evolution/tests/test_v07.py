"""Question dependence, leakage, masking, and retention-first gates."""
from __future__ import annotations

import json

import pytest

from src.dataset_verifier import read_split
from src.v07_data import build, render, verify
from src.v07_selection import eligible, select
from src.v07_teacher import verify_response
from src.v07_train import sampling_plan


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    folder = tmp_path_factory.mktemp("v07") / "frozen"
    build(folder, train_groups=20, validation_groups=20, test_groups=10)
    assert verify(folder)["splits"]["validation"]["question_pairs"] == 40
    return folder


def test_question_and_fact_switch(frozen):
    rows = read_split(frozen, "validation")
    qpair = next(row["question_pair_id"] for row in rows if row["question_pair_id"])
    questions = [row for row in rows if row["question_pair_id"] == qpair]
    assert questions[0]["context"] == questions[1]["context"]
    assert questions[0]["question"] != questions[1]["question"]
    assert questions[0]["answer"] != questions[1]["answer"]
    fpair = next(row["fact_pair_id"] for row in rows if row["fact_pair_id"])
    swaps = [row for row in rows if row["fact_pair_id"] == fpair]
    assert swaps[0]["question"] == swaps[1]["question"]
    assert swaps[0]["answer"] != swaps[1]["answer"]


def test_bilingual_distractors_and_balance(frozen):
    rows = read_split(frozen, "test_distractors")
    assert {row["language"] for row in rows} == {"en", "id"}
    assert all(len(row["facts"]["entries"]) == 3 for row in rows if row["level"] != 1)
    assert {row["target"] for row in rows} == {0, 1, None}
    for row in rows:
        assert render(row["facts"], row["language"], row["template"], row["target"]) == (
            row["context"], row["question"], row["answer"])


def test_split_tamper_detected(frozen):
    path = frozen / "validation.jsonl"
    original = path.read_bytes()
    try:
        path.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="changed"):
            verify(frozen)
    finally:
        path.write_bytes(original)


def test_pair_aware_plan(frozen):
    rows = read_split(frozen, "train")
    first, stages = sampling_plan(rows, 12, 7)
    second, _ = sampling_plan(rows, 12, 7)
    assert first == second
    assert len(first) == 12 and all(len(batch) == 16 for batch in first)
    assert {item["stage"] for item in stages} == {1, 2, 3, 4}
    for batch in first:
        ids = [rows[index]["question_pair_id"] for index in batch]
        assert all(ids.count(key) % 2 == 0 for key in set(ids) if key)


def test_teacher_facts_and_answer_cannot_change(frozen):
    base = next(row for row in read_split(frozen, "train") if row["target"] is not None)
    context, question, answer = render(base["facts"], base["language"], 1, base["target"])
    payload = {"language": base["language"], "facts": base["facts"], "target": base["target"],
               "template": 1, "context": context, "question": question, "answer": answer}
    row, reason = verify_response(json.dumps(payload), base, set())
    assert reason == "accepted" and row["answer"] == answer
    payload["answer"] = "incorrect"
    assert verify_response(json.dumps(payload), base, set())[1] == "unverified_paraphrase_quarantine"


def test_retention_precedes_accuracy():
    gates = {"maximum_en_prose_loss_increase": .3, "maximum_id_prose_loss_increase": .3,
             "maximum_peak_ram_bytes": 2_000_000_000, "minimum_question_pair_accuracy": .6,
             "minimum_question_pair_wilson_lower": .5, "minimum_strong_distractor_accuracy": .65,
             "minimum_answerable_accuracy": .7, "minimum_over_first_attribute": .05,
             "minimum_over_last_attribute": .05, "maximum_answerable_unknown_fraction": .15}
    base = {"prose": {"en": {"loss": 6.3}, "id": {"loss": 6.6}}}
    good = {"prose": {"en": {"loss": 6.4}, "id": {"loss": 6.7}},
            "summary": {"validation": {"correct": 90, "n": 100,
                                       "references": {"first_attribute": 45, "last_attribute": 45}},
                        "validation_question_pairs": {"accuracy": .8, "wilson_95": [.7, .9]},
                        "validation_distractor": {"accuracy": .8},
                        "validation_answerable": {"accuracy": .9, "unknown_predictions": 0, "n": 80}},
            "inference_tokens_per_second_median": 40}
    damaged = {**good, "prose": {"en": {"loss": 9}, "id": {"loss": 9}},
               "summary": {**good["summary"], "validation_question_pairs": {"accuracy": 1,
                                                                                  "wilson_95": [.95, 1]}}}
    training = {"status": "complete", "peak_rss_bytes": 100_000_000}
    assert eligible(base, damaged, training, gates, integrity=True, regressions=True)["first_failure"] == "english_retention"
    result = select(base, {"good": good, "damaged": damaged},
                    {"good": training, "damaged": training}, gates, integrity=True, regressions=True)
    assert result["selected"] == "good" and not result["confirmation_opened"]


def test_answer_only_masking(frozen):
    from src.student_adapter import encode_rows, load_tokenizer, validate_checkpoint
    from src.common import ROOT
    source = (ROOT / "../tinylm/results/runs/v03-miracl-5m-20261012/step_000403.pt").resolve()
    manifest = (ROOT / "../tinylm/data/processed/v03_miracl_20190201_20261012_c/manifest.json").resolve()
    checked = validate_checkpoint(source, manifest)
    tokenizer = load_tokenizer(manifest.parent / checked["manifest"]["tokenizer_path"],
                               checked["config"].vocab_size, checked["manifest"]["tokenizer_sha256"])
    rows = [next(row for row in read_split(frozen, "train") if row["language"] == lang)
            for lang in ("en", "id")]
    encoded = encode_rows(rows, tokenizer, checked["config"].context_length)
    assert all((labels == -100).any() and (labels != -100).any() for _, labels in encoded)
    assert all(len(x) <= 256 for x, _ in encoded)


def test_paired_evaluation_reproducible_and_sealed(frozen):
    from src.v07_eval import summarize
    source = read_split(frozen, "validation")
    rows = []
    for row in source:
        valid = {name: False for name in ("always_unknown", "most_common", "first_attribute",
                                           "last_attribute", "lexical_extraction")}
        rows.append({**row, "normalized_correct": row["target"] is None,
                     "exact_correct": False, "invalid": False, "empty": False,
                     "predicted_unknown": row["target"] is None, "normalized_output":
                     "unknown" if row["target"] is None else "red", "references": valid})
    first = summarize(rows)
    assert first == summarize(rows)
    assert first["validation_question_pairs"]["both_correct"] == 0
    assert "confirmation" not in first


def test_invalid_candidate_rejected_before_ranking():
    from src.v07_selection import eligible
    gates = {"maximum_en_prose_loss_increase": .3, "maximum_id_prose_loss_increase": .3,
             "maximum_peak_ram_bytes": 2_000_000_000, "minimum_question_pair_accuracy": .6,
             "minimum_question_pair_wilson_lower": .5, "minimum_strong_distractor_accuracy": .65,
             "minimum_answerable_accuracy": .7, "minimum_over_first_attribute": .05,
             "minimum_over_last_attribute": .05, "maximum_answerable_unknown_fraction": .15}
    baseline = {"prose": {"en": {"loss": 6}, "id": {"loss": 6}}}
    model = {"prose": {"en": {"loss": 6}, "id": {"loss": 6}},
             "summary": {"validation": {"correct": 90, "n": 100,
                                        "references": {"first_attribute": 40, "last_attribute": 40}},
                         "validation_question_pairs": {"accuracy": .9, "wilson_95": [.8, 1]},
                         "validation_distractor": {"accuracy": .9},
                         "validation_answerable": {"accuracy": .9, "unknown_predictions": 0, "n": 80}}}
    training = {"status": "complete", "peak_rss_bytes": 100_000_000}
    judgment = eligible(baseline, model, training, gates, integrity=False, regressions=True)
    assert not judgment["eligible"] and judgment["first_failure"] == "integrity"


def test_exact_answer_ignores_only_document_terminator():
    from src.v07_exact_audit import exact_answer
    assert exact_answer("red<|endofdoc|>", "red")
    assert not exact_answer("Red<|endofdoc|>", "red")
    assert not exact_answer("red. <|endofdoc|>", "red")
