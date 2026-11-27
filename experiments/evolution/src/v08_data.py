"""Versioned pair records layered over independently frozen v0.8 rule data."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from .common import sha256, write_json
from .dataset_verifier import read_split
from .dataset_generator import NAMES, UNSEEN_NAMES
from .v07_data import SPLITS, build as build_rows, verify as verify_rows, render


def _bilingual_group(rng: random.Random, split: str, index: int) -> tuple[dict, str, int]:
    language = ("en", "id")[index % 2]
    names = UNSEEN_NAMES if split == "test_names" else NAMES
    count = 3 if split == "test_distractors" or (index // 2) % 4 == 0 else 2
    people = rng.sample(names, count)
    first_object = rng.randrange(6)
    second_object = first_object if split == "test_distractors" else rng.choice(
        [value for value in range(6) if value != first_object])
    objects = [first_object, second_object] + ([rng.randrange(6)] if count == 3 else [])
    first_color = (index // 2) % 6
    if split == "test_combinations":
        first_color = first_object
    elif first_color == first_object:
        first_color = (first_color + 1) % 6
    second_color = (first_color + 2) % 6
    while second_color in {first_color, second_object}:
        second_color = (second_color + 1) % 6
    colors = [first_color, second_color] + ([(first_color + 4) % 6] if count == 3 else [])
    return {"entries": [{"person": person, "object": obj, "color": color}
                        for person, obj, color in zip(people, objects, colors)]}, language, count


def groups(rows: list[dict]) -> list[dict]:
    paired: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["question_pair_id"]:
            paired[row["question_pair_id"]].append(row)
    result = []
    for key, pair in sorted(paired.items()):
        pair.sort(key=lambda row: row["target"])
        if len(pair) != 2 or pair[0]["context"] != pair[1]["context"] or \
                {row["target"] for row in pair} != {0, 1} or pair[0]["answer"] == pair[1]["answer"]:
            raise ValueError("Invalid inseparable question pair")
        for row in pair:
            if render(row["facts"], row["language"], row["template"], row["target"]) != (
                    row["context"], row["question"], row["answer"]):
                raise ValueError("Question target or answer is not rule-derived")
        result.append({"id": key, "split": pair[0]["split"], "language": pair[0]["language"],
                       "task_type": "question_switch", "context": pair[0]["context"],
                       "facts": pair[0]["facts"], "questions": [row["question"] for row in pair],
                       "answers": [row["answer"] for row in pair],
                       "row_ids": [row["id"] for row in pair],
                       "targets": [0, 1], "verification": "v08-structured-rule-v1"})
    return result


def build(folder: Path, *, train_groups: int = 200, validation_groups: int = 100,
          test_groups: int = 30, train_seed: int = 808, evaluation_seed: int = 1808) -> dict:
    build_rows(folder, train_groups=train_groups, validation_groups=validation_groups,
               test_groups=test_groups, train_seed=train_seed, evaluation_seed=evaluation_seed,
               group_builder=_bilingual_group,
               single_selector=lambda index: (index // 2) % 4 == 0)
    record = {"generator": "v08-pair-records-v1", "rows_manifest_sha256": sha256(folder / "manifest.json"),
              "splits": {}}
    for split in SPLITS:
        items = groups(read_split(folder, split))
        path = folder / f"{split}_pairs.jsonl"
        path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")
        record["splits"][split] = {"file": path.name, "sha256": sha256(path), "count": len(items)}
    write_json(folder / "pair_manifest.json", record)
    return record


def verify(folder: Path) -> dict:
    row_audit = verify_rows(folder)
    record = json.loads((folder / "pair_manifest.json").read_text(encoding="utf-8"))
    if record["generator"] != "v08-pair-records-v1" or record["rows_manifest_sha256"] != sha256(folder / "manifest.json"):
        raise ValueError("Row/pair manifest identity mismatch")
    if set(record["splits"]) != set(SPLITS):
        raise ValueError("Incomplete pair manifest")
    for split in SPLITS:
        path = folder / record["splits"][split]["file"]
        if sha256(path) != record["splits"][split]["sha256"]:
            raise ValueError(f"Frozen {split} pair records changed")
        expected = groups(read_split(folder, split))
        actual = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if sha256(path) != record["splits"][split]["sha256"] or actual != expected or \
                len(actual) != record["splits"][split]["count"]:
            raise ValueError(f"Frozen {split} pair records changed")
    return {"rows": row_audit, "pair_manifest_sha256": sha256(folder / "pair_manifest.json"),
            "splits": record["splits"]}
