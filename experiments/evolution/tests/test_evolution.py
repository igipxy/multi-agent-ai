"""Small offline checks for the reviewed v0.5 controller boundaries."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.error import URLError

import pytest

from src.dataset_generator import build, render
from src.dataset_verifier import read_split, teacher_prompt, verify_splits, verify_teacher
from src.evaluator import normalize, wilson
from src.model_registry import ModelRegistry
from src.promotion import decide, paired_p_value
from src.student_adapter import train, validate_checkpoint
from src.teacher_client import TeacherSession, loopback_url, request_json


@pytest.fixture
def data(tmp_path: Path) -> Path:
    folder = tmp_path / "dataset"
    build(folder, train_count=20, validation_count=10, test_count=10,
          train_seed=101, evaluation_seed=202)
    return folder


def test_frozen_splits_and_hashes(data: Path) -> None:
    verified = verify_splits(data)
    assert verified["unique_scenarios"] == 70
    assert verified["counts"]["train"] == 20
    (data / "test_id.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash changed"):
        read_split(data, "test_id")


def test_teacher_schema_ground_truth_and_quarantine(data: Path) -> None:
    base = read_split(data, "train")[0]
    context, question, answer = render(base["facts"], base["task"], base["language"], 3)
    obj = {"language": base["language"], "task_type": base["task"],
           "facts": base["facts"], "context": context,
           "question": question, "proposed_answer": answer}
    assert "JSON object" in teacher_prompt(base)
    used: set[str] = set()
    row, reason = verify_teacher(json.dumps(obj), base, used)
    assert reason == "accepted" and row["answer"] == answer
    assert verify_teacher(json.dumps(obj), base, used)[1] == "duplicate"
    obj["proposed_answer"] = "wrong"
    assert verify_teacher(json.dumps(obj), base, set())[1] == "unverified_paraphrase_quarantine"
    obj["facts"] = {**base["facts"], "person": "Attacker"}
    assert verify_teacher(json.dumps(obj), base, set())[1] == "facts_changed"
    assert verify_teacher("not json", base, set())[1] == "malformed_json"


def test_teacher_transport_loopback_and_timeout() -> None:
    assert loopback_url(18082, "/v1/models") == "http://127.0.0.1:18082/v1/models"
    for port, route in [(80, "/x"), (18082, "http://example.com"), (18082, "//example.com")]:
        with pytest.raises(ValueError):
            loopback_url(port, route)

    class TimedOut:
        def open(self, request, timeout):
            assert request.full_url.startswith("http://127.0.0.1:")
            raise URLError("timed out")

    with pytest.raises(URLError):
        request_json(18082, "/v1/models", None, 0.01, TimedOut())


def test_teacher_structured_response_and_bounded_retries(monkeypatch) -> None:
    import src.teacher_client as client
    session = TeacherSession.__new__(TeacherSession)
    session.config = {"temperature": 0.2, "top_p": 0.9, "max_tokens": 32,
                      "seed": 7, "timeout_seconds": 0.1, "retries": 1,
                      "prompt_version": "test"}
    session.model_settings = {}
    session.model_path = Path("local.gguf")
    session.model_sha256 = "fake-hash"
    session.port = 18082
    session.opener = object()
    calls = []

    def response(port, route, body, timeout, opener):
        calls.append(body)
        if len(calls) == 1:
            raise TimeoutError("simulated")
        return {"choices": [{"message": {"content": '{"answer":"blue"}'}}]}

    monkeypatch.setattr(client, "request_json", response)
    result = session.propose("local prompt")
    assert result["request_attempts"] == 2
    assert result["content"] == '{"answer":"blue"}'
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert calls[0]["seed"] == 7

    def malformed(*args):
        return {"choices": []}

    monkeypatch.setattr(client, "request_json", malformed)
    with pytest.raises(RuntimeError, match="bounded retries"):
        session.propose("local prompt")


def test_registry_integrity_and_promotion_math(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"test checkpoint")
    registry = ModelRegistry(tmp_path / "models.json")
    registry.register("baseline", checkpoint, "baseline")
    with pytest.raises(ValueError):
        registry.transition("baseline", "promoted", "missing")
    candidate = tmp_path / "candidate.pt"
    candidate.write_bytes(b"candidate")
    registry.register("candidate", candidate, "candidate", parent="baseline")
    registry.transition("candidate", "rejected", "failed gate")
    assert ModelRegistry(registry.path).data["models"]["candidate"]["state"] == "rejected"
    candidate.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        ModelRegistry(registry.path)
    b = [{"id": str(i), "split": "validation", "normalized_correct": False} for i in range(8)]
    c = [{**row, "normalized_correct": True} for row in b]
    assert paired_p_value(b, c, "validation") < 0.05
    assert normalize(" Blue.\nextra") == "blue"
    assert wilson(0, 10)[0] == 0


def test_failed_promotion_and_resource_bounds(tmp_path: Path) -> None:
    rows = [{"id": str(i), "split": "validation", "normalized_correct": False} for i in range(4)]
    rows += [{"id": str(i), "split": "test_id", "normalized_correct": False} for i in range(4)]
    summary = {"validation": {"accuracy": 0, "heuristic": 2, "n": 4},
               "test_id": {"accuracy": 0}, "test_id_attribute": {"accuracy": 0}}
    evidence = {"rows": rows, "summary": summary,
                "prose": {"en": {"loss": 6}, "id": {"loss": 6}}}
    from src.common import ROOT, read_yaml
    decision = decide(evidence, evidence, read_yaml(ROOT / "configs/promotion.yaml"),
                      integrity=True, training={"status": "complete", "peak_rss_bytes": 1,
                                                "config": {"evolution": {"max_peak_ram_bytes": 2}}},
                      regressions_passed=True)
    assert decision["decision"] == "rejected"
    with pytest.raises(ValueError, match="reviewed bounds"):
        train(baseline=tmp_path / "missing.pt", foundation_manifest=tmp_path / "missing.json",
              dataset_dir=tmp_path, teacher_rows=[], run_dir=tmp_path / "run",
              settings={"steps": 1001, "batch_size": 16})


def test_real_foundation_checkpoint_compatibility() -> None:
    from src.common import TINY
    checkpoint = TINY / "results/runs/v03-miracl-5m-20261012/step_000403.pt"
    manifest = TINY / "data/processed/v03_miracl_20190201_20261012_c/manifest.json"
    validated = validate_checkpoint(checkpoint, manifest)
    assert validated["config"].vocab_size == 8192
    assert validated["config"].context_length == 256
