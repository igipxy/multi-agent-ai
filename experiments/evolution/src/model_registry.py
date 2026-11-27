"""Research-only checkpoint lineage; no desktop deployment side effects."""
from __future__ import annotations

import json
from pathlib import Path

from .common import sha256, utc_now, write_json

STATES = {"baseline", "candidate", "promoted", "rejected", "archived"}


class ModelRegistry:
    def __init__(self, path: Path):
        self.path = path
        if path.exists():
            self.data = json.loads(path.read_text(encoding="utf-8"))
            self.validate()
        else:
            self.data = {"schema": 1, "models": {}}

    def validate(self) -> None:
        if self.data.get("schema") != 1 or not isinstance(self.data.get("models"), dict):
            raise ValueError("Invalid model registry schema")
        for identifier, row in self.data["models"].items():
            if row["state"] not in STATES or not Path(row["checkpoint"]).is_file():
                raise ValueError(f"Broken registry entry {identifier}")
            if sha256(Path(row["checkpoint"])) != row["sha256"]:
                raise ValueError(f"Checkpoint hash mismatch in registry entry {identifier}")

    def register(self, identifier: str, checkpoint: Path, state: str,
                 parent: str | None = None, evidence: str | None = None) -> None:
        if state not in STATES or identifier in self.data["models"]:
            raise ValueError("Unknown state or existing model identifier")
        if parent is not None and parent not in self.data["models"]:
            raise ValueError("Unknown parent model")
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        self.data["models"][identifier] = {"checkpoint": str(checkpoint.resolve()),
            "sha256": sha256(checkpoint), "state": state, "parent": parent,
            "evidence": evidence, "created_utc": utc_now()}
        self.save()

    def transition(self, identifier: str, state: str, evidence: str) -> None:
        if state not in {"promoted", "rejected", "archived"}:
            raise ValueError("Invalid registry transition")
        row = self.data["models"][identifier]
        if row["state"] != "candidate":
            raise ValueError("Only a candidate can be promoted or rejected")
        if state == "promoted" and not Path(evidence).is_file():
            raise ValueError("Promotion requires saved evidence")
        row["state"] = state
        row["evidence"] = evidence
        row["decided_utc"] = utc_now()
        self.save()

    def save(self) -> None:
        self.validate()
        write_json(self.path, self.data, replace=True)
