"""Mechanical checks; arbitrary teacher paraphrases are quarantined."""
from __future__ import annotations

import json
from pathlib import Path

from .common import sha256, text_hash
from .dataset_generator import TASKS, NAMES, OBJECTS, COLORS, reserved_entity, render

REQUIRED_TEACHER = {"language", "task_type", "facts", "context", "question", "proposed_answer"}


def read_split(folder: Path, split: str) -> list[dict]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["splits"][split]
    file = folder / entry["file"]
    if sha256(file) != entry["sha256"]:
        raise ValueError(f"Frozen {split} hash changed")
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
    if len(rows) != entry["count"]:
        raise ValueError(f"Frozen {split} row count changed")
    return rows


def verify_splits(folder: Path) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    seen_scenarios: set[str] = set()
    seen_prompts: set[str] = set()
    counts = {}
    for split in manifest["splits"]:
        rows = read_split(folder, split)
        counts[split] = len(rows)
        for row in rows:
            scenario = text_hash(json.dumps(row["facts"], sort_keys=True))
            key = text_hash(row["context"] + "\n" + row["question"])
            if scenario in seen_scenarios or key in seen_prompts:
                raise ValueError(f"Scenario or prompt leakage in {split}")
            seen_scenarios.add(scenario)
            seen_prompts.add(key)
            expected = render(row["facts"], row["task"], row["language"], row["template"])
            if expected != (row["context"], row["question"], row["answer"]):
                raise ValueError(f"Rule/label mismatch in {split}: {row['id']}")
            facts = row["facts"]
            if split != "test_combinations" and (
                    facts["object"] == facts["color"] or reserved_entity(facts["person"], facts["other"])):
                raise ValueError(f"Reserved combination leaked into {split}")
            if split == "test_combinations" and row["task"] in {"attribute", "ownership"}:
                if facts["object"] != facts["color"]:
                    raise ValueError("Candidate combination target is not reserved")
            if split == "test_combinations" and row["task"] not in {"attribute", "ownership"}:
                if not reserved_entity(facts["person"], facts["other"]):
                    raise ValueError("Candidate entity pair is not reserved")
            if split == "test_templates" and row["template"] != 2:
                raise ValueError("Test-only template missing")
            if split == "train" and row["template"] not in (0, 1):
                raise ValueError("Test-only template leaked into training")
    return {"counts": counts, "unique_scenarios": len(seen_scenarios),
            "unique_prompts": len(seen_prompts), "manifest_sha256": sha256(folder / "manifest.json")}


def teacher_prompt(base: dict) -> str:
    context, question, answer = render(base["facts"], base["task"], base["language"], 3)
    data = {"language": base["language"], "task_type": base["task"],
            "facts": base["facts"], "context": context, "question": question,
            "proposed_answer": answer}
    return ("Propose one concise linguistic variation of this training example. "
            "For this first auditable pilot, use the reviewed wording and exact facts below; "
            "return exactly one JSON object with these fields and no commentary. "
            "Unsupported creative rewrites will be sent to manual review.\n"
            + json.dumps(data, ensure_ascii=False))


def verify_teacher(content: str, base: dict, used: set[str]) -> tuple[dict | None, str]:
    try:
        value = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None, "malformed_json"
    if not isinstance(value, dict) or set(value) != REQUIRED_TEACHER:
        return None, "schema_mismatch"
    if value["facts"] != base["facts"] or value["task_type"] != base["task"]:
        return None, "facts_changed"
    if value["language"] != base["language"]:
        return None, "language_changed"
    if not all(isinstance(value[k], str) and 0 < len(value[k]) <= 500 for k in
               ("context", "question", "proposed_answer")):
        return None, "invalid_text_fields"
    expected = render(base["facts"], base["task"], base["language"], 3)
    if (value["context"], value["question"], value["proposed_answer"]) != expected:
        return None, "unverified_paraphrase_quarantine"
    key = text_hash(value["context"] + "\n" + value["question"])
    if key in used:
        return None, "duplicate"
    used.add(key)
    return {"id": f"teacher-{base['id']}", "track": "qwen_assisted_verified",
            "split": "train", "task": base["task"], "language": base["language"],
            "facts": base["facts"], "scenario_sha256": base["scenario_sha256"],
            "template": 3, "context": value["context"], "question": value["question"],
            "answer": expected[2], "validation": "exact reviewed grammar and independent fact rule"}, "accepted"
