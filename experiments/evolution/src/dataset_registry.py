"""Append-only dataset provenance records with accepted/rejected teacher suggestions."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .common import sha256, write_json, utc_now


def record(folder: Path, accepted: list[dict], rejected: list[dict],
           teacher_calls: list[dict], output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    base = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    result = {"dataset_id": folder.name, "created_utc": utc_now(),
              "rule_manifest_sha256": sha256(folder / "manifest.json"),
              "rule_generator": base["generator"], "train_seed": base["train_seed"],
              "evaluation_seed": base["evaluation_seed"],
              "tracks": {"deterministic_train": base["splits"]["train"]["count"],
                         "qwen_assisted_verified_train": len(accepted),
                         "human_foundation_training_windows": "see training log"},
              "teacher_requests": len(teacher_calls),
              "accepted": len(accepted), "rejected": len(rejected),
              "rejection_reasons": dict(Counter(r["reason"] for r in rejected)),
              "teacher_models": sorted({r.get("model_sha256") for r in teacher_calls if r.get("model_sha256")}),
              "teacher_prompt_versions": sorted({r.get("prompt_version") for r in teacher_calls if r.get("prompt_version")}),
              "validation": "reviewed grammar plus independent structured-fact rules",
              "license": {"teacher": "Qwen3.5-2B / Unsloth GGUF Apache-2.0; retain notices on redistribution",
                          "rule_text": "project-authored",
                          "foundation_prose": "2019 Wikipedia via MIRACL; attribution/share-alike applies"},
              "splits": base["splits"]}
    write_json(output, result)
    return result
