"""Read-only final integrity audit for the completed scaling study."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from experiments.tinylm.src.tokenizer import file_sha256
from .study import ROOT, atomic_json, verify_balanced_schedule, verify_frozen


def audit() -> dict:
    raw, _, manifest = verify_frozen()
    verify_balanced_schedule(manifest)
    summaries = {}
    for name in ("5m", "20m", "50m"):
        path = ROOT / "checkpoints" / f"{raw['id']}-balanced-{name}" / "summary.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record["status"] != "complete" or record["processed_tokens"] != 99_840 or
                file_sha256(Path(record["checkpoint"])) != record["checkpoint_sha256"]):
            raise ValueError(f"Incomplete or changed scaling checkpoint: {name}")
        summaries[name] = record["checkpoint_sha256"]
    selection = json.loads((ROOT / "evaluations" / "selection.json").read_text(encoding="utf-8"))
    if selection["context_confirmation_opened"] or any(
            (ROOT / "evaluations" / name / "context_confirmation.json").exists()
            for name in summaries):
        raise ValueError("Context confirmation was unexpectedly opened")
    resumed = ROOT / "checkpoints" / f"{raw['id']}-resume-check" / "step_000195.pt"
    continuous = ROOT / "checkpoints" / f"{raw['id']}-balanced-5m" / "step_000195.pt"
    a = torch.load(continuous, map_location="cpu", weights_only=False)
    b = torch.load(resumed, map_location="cpu", weights_only=False)
    weights_equal = all(torch.equal(a["model"][key], b["model"][key]) for key in a["model"])
    scheduler_equal = a["scheduler"] == b["scheduler"]
    if not weights_equal or not scheduler_equal or a["step"] != b["step"]:
        raise ValueError("Resumed checkpoint differs from uninterrupted control")
    return {"checkpoint_sha256": summaries, "frozen_data_verified": True,
            "balanced_schedule_verified": True, "context_confirmation_sealed": True,
            "resumed_5m_weights_identical": weights_equal,
            "resumed_5m_scheduler_identical": scheduler_equal}


if __name__ == "__main__":
    result = audit()
    atomic_json(ROOT / "benchmarks" / "final_integrity.json", result)
    print(json.dumps(result, indent=2))
