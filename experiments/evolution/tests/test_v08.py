"""Pair-atomic sampling and differentiable conditional-answer ranking."""
from __future__ import annotations

import json

import pytest
import torch

from src.dataset_verifier import read_split
from src.v08_contrast import contrastive_loss, sequence_log_probability
from src.v08_data import build, groups, verify
from src.v08_sampler import plan, verify_batch
from src.v08_train import negative_rows


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    folder = tmp_path_factory.mktemp("v08") / "frozen"
    build(folder, train_groups=20, validation_groups=20, test_groups=10)
    return folder


def test_pair_records_and_bilingual_balance(frozen):
    audit = verify(frozen)
    assert audit["splits"]["validation"]["count"] == 40
    pairs = groups(read_split(frozen, "train"))
    assert {pair["language"] for pair in pairs} == {"en", "id"}
    assert all(pair["answers"][0] != pair["answers"][1] for pair in pairs)
    assert all(pair["targets"] == [0, 1] for pair in pairs)


def test_pair_preserving_replay_schedule(frozen):
    rows = read_split(frozen, "train")
    first = plan(rows, 16, 88)
    assert first == plan(rows, 16, 88)
    for item in first:
        check = verify_batch(rows, item)
        assert check["complete_pairs"] == check["selected_pairs"] == 6
        assert item["language_pairs"] == {"en": 3, "id": 3}
        assert len(item["indexes"]) == 16


def test_negative_is_other_fact_not_prompt_leak(frozen):
    rows = read_split(frozen, "train")
    neg = negative_rows(rows)
    for index, alternate in list(neg.items())[:20]:
        assert alternate["context"] == rows[index]["context"]
        assert alternate["question"] == rows[index]["question"]
        assert alternate["answer"] != rows[index]["answer"]


def test_multitoken_length_normalization_and_mask():
    logits = torch.tensor([[[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
                           [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]]], requires_grad=True)
    labels = torch.tensor([[-100, 1, 2], [-100, 1, -100]])
    scores = sequence_log_probability(logits, labels)
    assert scores.shape == (2,) and torch.allclose(scores[0], scores[1])
    scores.sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.equal(logits.grad[:, 0], torch.zeros_like(logits.grad[:, 0]))


def test_contrastive_margin_improves_and_gradient_is_finite():
    logits = torch.nn.Parameter(torch.tensor([0., 0.]))
    optimizer = torch.optim.SGD([logits], lr=.5)
    before = None
    for _ in range(20):
        optimizer.zero_grad()
        pos = torch.log_softmax(logits, 0)[0:1]
        neg = torch.log_softmax(logits, 0)[1:2]
        loss, margin = contrastive_loss(pos, neg, weight=.5)
        if before is None:
            before = margin.item()
        loss.backward()
        assert torch.isfinite(logits.grad).all()
        optimizer.step()
    assert margin.item() > before + 1


def test_loss_weight_bounds():
    with pytest.raises(ValueError):
        contrastive_loss(torch.ones(2), torch.zeros(2), weight=-1)
    with pytest.raises(ValueError):
        contrastive_loss(torch.ones(2), torch.zeros(2), weight=3)


def test_frozen_pair_manifest_detects_mutation(frozen):
    path = frozen / "validation_pairs.jsonl"
    original = path.read_bytes()
    try:
        path.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="changed"):
            verify(frozen)
    finally:
        path.write_bytes(original)


def test_answer_mask_and_context_bound(frozen):
    from src.common import ROOT
    from src.student_adapter import encode_rows, load_tokenizer, validate_checkpoint
    source = (ROOT / "../tinylm/results/runs/v03-miracl-5m-20261012/step_000403.pt").resolve()
    foundation = (ROOT / "../tinylm/data/processed/v03_miracl_20190201_20261012_c/manifest.json").resolve()
    checked = validate_checkpoint(source, foundation)
    tokenizer = load_tokenizer(foundation.parent / checked["manifest"]["tokenizer_path"],
                               checked["config"].vocab_size, checked["manifest"]["tokenizer_sha256"])
    rows = read_split(frozen, "train")
    encoded = encode_rows(rows, tokenizer, checked["config"].context_length)
    assert all(len(x) <= 256 and (y == -100).any() and (y != -100).any() for x, y in encoded)
    neg = encode_rows(list(negative_rows(rows).values()), tokenizer, checked["config"].context_length)
    assert all(len(x) <= 256 for x, _ in neg)


def test_retention_first_selection_and_failed_promotion():
    from src.v08_selection import select
    gates = {"maximum_en_prose_loss_increase": .3, "maximum_id_prose_loss_increase": .3,
             "maximum_peak_ram_bytes": 2_147_483_648, "minimum_question_pair_accuracy": .3,
             "minimum_question_pair_wilson_lower": .24, "minimum_strong_distractor_accuracy": .65,
             "minimum_answerable_accuracy": .65, "minimum_ranking_pair_accuracy": .65,
             "minimum_ranking_margin": .1, "minimum_over_first_attribute": .05,
             "minimum_over_last_attribute": .05, "maximum_answerable_unknown_fraction": .15}
    baseline = {"prose": {"en": {"loss": 6}, "id": {"loss": 6}}}
    good = {"prose": {"en": {"loss": 6.1}, "id": {"loss": 6.1}},
            "summary": {"validation": {"accuracy": .8, "n": 100,
                                       "references": {"first_attribute": 40, "last_attribute": 40}},
                        "validation_question_pairs": {"accuracy": .6, "wilson_95": [.5, .7]},
                        "test_distractors_answerable": {"accuracy": .8},
                        "validation_answerable": {"accuracy": .8, "unknown_predictions": 0, "n": 80}},
            "inference_tokens_per_second_median": 100}
    damaged = {**good, "prose": {"en": {"loss": 9}, "id": {"loss": 9}},
               "summary": {**good["summary"], "validation_question_pairs":
                           {"accuracy": .9, "wilson_95": [.8, 1]}}}
    rank = {"summary": {"validation_all": {"pair_accuracy": .8, "mean_margin": .4}}}
    training = {"status": "complete", "pair_completeness": 1., "peak_rss_bytes": 500_000_000}
    selected = select(baseline, {"a": good, "b": damaged}, {"a": rank, "b": rank},
                      {"a": training, "b": training}, gates, integrity=True, regressions=True)
    assert selected["selected"] == "a"
    assert selected["judgments"]["b"]["first_failure"] == "english_retention"


def test_tiny_transformer_learns_two_question_rankings():
    from src.student_adapter import ModelConfig, TinyLM
    torch.manual_seed(8)
    torch.set_num_threads(1)
    model = TinyLM(ModelConfig(vocab_size=24, n_layers=1, d_model=24,
                               n_heads=4, d_ff=48, context_length=12))
    # Same three-token context; token 4/5 is the changed question. Answer 7/8
    # reverses between the two questions. Token 9 ends the answer.
    def examples(answers):
        x = torch.tensor([[1, 2, 3, question, 6, answer]
                          for question, answer in zip((4, 5), answers)], dtype=torch.long)
        y = torch.tensor([[-100, -100, -100, -100, answer, 9] for answer in answers])
        return x, y
    px, py = examples((7, 8))
    nx, ny = examples((8, 7))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    with torch.no_grad():
        p, _ = model(px)
        n, _ = model(nx)
        initial = (sequence_log_probability(p, py) - sequence_log_probability(n, ny)).mean().item()
    for _ in range(25):
        optimizer.zero_grad()
        positive_logits, ce = model(px, py)
        negative_logits, _ = model(nx)
        aux, margin = contrastive_loss(sequence_log_probability(positive_logits, py),
                                       sequence_log_probability(negative_logits, ny), weight=.5)
        (ce + aux).backward()
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters())
        optimizer.step()
    with torch.no_grad():
        p, _ = model(px)
        n, _ = model(nx)
        final = sequence_log_probability(p, py) - sequence_log_probability(n, ny)
    assert final.min().item() > 0 and final.mean().item() > initial + .5
