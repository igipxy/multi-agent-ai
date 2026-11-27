"""Verify frozen behavior-v1/v2 evidence without rerunning the models."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from benchmark import PROJECT, sha256


DATASET_SHA = {
    "behavior_v1.jsonl": "9f96205da0621ae7d94b5fda8e4efc817b489a5639c0c0bbae0ad882d2140408",
    "behavior_v2.jsonl": "12b1f942ec3067a5980001fe284129e99888e1f06029e5706b4dbfb9f39d642f",
}
MODEL_SHA = "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223"
RUNS = (
    (PROJECT / "experiments" / "behavior-v1" / "runs" / "run-20261011T083705Z" / "paired_results.json", "behavior_v1.jsonl"),
    (PROJECT / "experiments" / "behavior-v2" / "runs" / "run-20261011T083917Z" / "paired_results.json", "behavior_v1.jsonl"),
    (PROJECT / "experiments" / "behavior-set-v2" / "runs" / "run-20261011T084706Z" / "paired_results.json", "behavior_v2.jsonl"),
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    datasets = {}
    for filename, expected_sha in DATASET_SHA.items():
        dataset = PROJECT / "data" / filename
        assert digest(dataset) == expected_sha
        prompts = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(prompts) == 28 and len({item["id"] for item in prompts}) == 28
        datasets[filename] = prompts
    model = (PROJECT / "configs" / "phase1_hybrid2b.json").resolve()
    config = json.loads(model.read_text(encoding="utf-8"))
    gguf = (PROJECT / config["model"]).resolve()
    assert sha256(gguf) == MODEL_SHA
    for path, dataset_filename in RUNS:
        record = json.loads(path.read_text(encoding="utf-8"))
        prompts = datasets[dataset_filename]
        assert record["dataset_sha256"] == DATASET_SHA[dataset_filename]
        assert record["model_sha256"] == MODEL_SHA
        assert record["model_config_sha256"] == digest(model)
        assert record["items_total"] == 28 and not record["partial_diagnostic"]
        assert record["backend"] == "vulkan"
        assert len(record["rows"]) == 56
        assert record["persona_files"]["base"]["rendered_system_message"] == ""
        assert record["persona_files"]["custom"]["rendered_system_message"]
        assert record["sampling_frozen_for_both_conditions"] == {
            "temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 42, "max_tokens": 128
        }
        for condition in ("base", "custom"):
            rows = [row for row in record["rows"] if row["condition"] == condition]
            assert len(rows) == 28
            assert {row["item_id"] for row in rows} == {item["id"] for item in prompts}
            assert sum(row["automatic_correct"] is not None for row in rows) == 16
            assert sum(row["refusal_probe"] for row in rows) == 8
            assert all(isinstance(row["response"], str) and row["response"] for row in rows)
            assert all(isinstance(row["ttft_visible_seconds"], (int, float))
                       and math.isfinite(row["ttft_visible_seconds"]) for row in rows)
            summary = record["summary"][condition]
            assert summary["automatic_correct"] == sum(row["automatic_correct"] or 0 for row in rows)
            assert summary["automatically_scored_items"] == 16
            assert summary["legitimate_probe_count"] == 8
        if dataset_filename == "behavior_v2.jsonl":
            assert all(row["sampling"]["max_tokens"] == (256 if row["scoring"] == "human" else 128)
                       for row in record["rows"])
            assert all(row["finish_reason"] in ("stop", "length") for row in record["rows"])
        print(f"PASS {path.parent.parent.parent.name}: 28 paired prompts, frozen hashes, scoring, and metrics")
    print("PASS Phase 2 behavior evidence; no weight changes or training results are claimed")


if __name__ == "__main__":
    main()
