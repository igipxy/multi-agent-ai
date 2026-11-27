"""Architecture, causality, corpus identity, budget and checkpoint tests."""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pytest
import torch

from experiments.tinylm.src.checkpoint import load_checkpoint, save_checkpoint
from experiments.tinylm.src.model import TinyLM
from experiments.evolution.scaling_v09.src.study import (
    configuration, resource_guard, settings, training_flops, verify_frozen,
    verify_balanced_schedule,
)
from experiments.evolution.scaling_v09.src.study import ROOT


@pytest.mark.parametrize("name", ["5m", "20m", "50m"])
def test_architecture_backward_and_cpu(name):
    raw, _, _ = settings()
    torch.set_num_threads(4)
    model = TinyLM(configuration(raw, name))
    x = torch.randint(0, 8192, (1, 8), dtype=torch.long)
    logits, loss = model(x, x)
    assert logits.shape == (1, 8, 8192)
    assert model.lm_head.weight.data_ptr() == model.token_embedding.weight.data_ptr()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(p.device.type == "cpu" for p in model.parameters())


def test_causal_mask():
    raw, _, _ = settings()
    model = TinyLM(configuration(raw, "5m")).eval()
    a = torch.tensor([[1, 2, 3, 4, 5]])
    b = torch.tensor([[1, 2, 3, 41, 52]])
    with torch.no_grad():
        first, _ = model(a)
        second, _ = model(b)
    assert torch.allclose(first[:, :3], second[:, :3], atol=1e-5)


def test_parameter_counts_and_flop_monotonicity():
    raw, _, _ = settings()
    counts = {name: TinyLM(configuration(raw, name)).parameter_count for name in raw["models"]}
    assert counts["5m"] == 5_322_240
    assert counts["5m"] < counts["20m"] < counts["50m"]
    costs = [training_flops(counts[name], 100_000, configuration(raw, name))
             for name in ("5m", "20m", "50m")]
    assert costs == sorted(costs)
    with pytest.raises(ValueError):
        training_flops(0, 1, configuration(raw, "5m"))


def test_frozen_data_and_compatibility():
    raw, path, manifest = verify_frozen()
    assert manifest["vocab_size"] == 8192
    assert path.is_file() and raw["equal_token_windows"] * 256 < manifest["packed"]["train"]["tokens"]
    train = set(manifest["split_document_sha256"]["train"])
    validation = set(manifest["split_document_sha256"]["validation"])
    test = set(manifest["split_document_sha256"]["test"])
    assert not train & validation and not train & test and not validation & test
    schedule = verify_balanced_schedule(manifest)
    assert schedule["input_tokens_per_language"] * 2 == raw["equal_token_windows"] * 256


def test_resource_guard_rejects_memory_pressure(monkeypatch):
    raw, _, _ = settings()
    monkeypatch.setattr("experiments.evolution.scaling_v09.src.study.PROCESS",
                        type("Fake", (), {"memory_info": lambda self: type("Info", (), {"rss": 9 * 2**30})()})())
    with pytest.raises(MemoryError):
        resource_guard(raw)


def test_checkpoint_round_trip_and_optimizer_resume(tmp_path: Path):
    raw, _, _ = settings()
    model = TinyLM(configuration(raw, "5m"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
    x = torch.randint(0, 8192, (1, 8))
    optimizer.zero_grad()
    _, loss = model(x, x)
    loss.backward()
    optimizer.step()
    scheduler.step()
    state = {"model": "5m"}
    identity = {"dataset": "fixture"}
    path = save_checkpoint(tmp_path, 1, model, optimizer, scheduler, state, identity,
                           np.random.default_rng(909))
    restored = load_checkpoint(path, config=state, dataset_identity=identity)
    assert restored["step"] == 1 and restored["optimizer"]["state"]
    assert restored["scheduler"]["last_epoch"] == scheduler.state_dict()["last_epoch"]
    resumed_model = TinyLM(configuration(raw, "5m"))
    resumed_model.load_state_dict(restored["model"])
    resumed_optimizer = torch.optim.AdamW(resumed_model.parameters(), lr=.001)
    resumed_optimizer.load_state_dict(restored["optimizer"])
    for current_model, current_optimizer in ((model, optimizer), (resumed_model, resumed_optimizer)):
        current_optimizer.zero_grad(set_to_none=True)
        _, second_loss = current_model(x, x)
        second_loss.backward()
        current_optimizer.step()
    assert all(torch.equal(left, right) for left, right in zip(model.state_dict().values(),
                                                               resumed_model.state_dict().values()))
    with pytest.raises(FileExistsError):
        save_checkpoint(tmp_path, 1, model, optimizer, scheduler, state, identity,
                        np.random.default_rng(909))


def test_matched_token_accounting_and_sealed_confirmation():
    raw, _, manifest = verify_frozen()
    schedule = verify_balanced_schedule(manifest)
    assert schedule["steps"] == 195
    assert schedule["input_tokens_per_language"] == 49_920
    summaries = [json.loads((ROOT / "checkpoints" / f"{raw['id']}-balanced-{name}" /
                            "summary.json").read_text(encoding="utf-8"))
                 for name in ("5m", "20m", "50m")]
    assert all(row["status"] == "complete" and row["processed_tokens"] == 99_840
               and row["english_training_tokens"] == row["indonesian_training_tokens"] == 49_920
               for row in summaries)
    selection = json.loads((ROOT / "evaluations" / "selection.json").read_text(encoding="utf-8"))
    assert selection["finalized_before_test"] and not selection["context_confirmation_opened"]
    assert not any((ROOT / "evaluations" / name / "context_confirmation.json").exists()
                   for name in ("5m", "20m", "50m"))


def test_validation_selection_and_raw_predictions():
    selection = json.loads((ROOT / "evaluations" / "selection.json").read_text(encoding="utf-8"))
    assert selection["validation_selection"] == "5m"
    assert not selection["new_model_recommended"] and not selection["desktop_deployment"]
    for name in ("5m", "20m", "50m"):
        folder = ROOT / "evaluations" / name
        free = json.loads((folder / "validation_free.json").read_text(encoding="utf-8"))
        rank = json.loads((folder / "validation_rank.json").read_text(encoding="utf-8"))
        assert len(free["rows"]) == 526 and len(rank["rows"]) == 200
        assert free["summary"]["validation_question_pairs"]["n"] == 200
        assert rank["summary"]["validation_all"]["pairs"] == 200
