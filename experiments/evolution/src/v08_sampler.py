"""Pair-atomic bilingual curriculum shared exactly by both experimental arms."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def plan(rows: list[dict], steps: int, seed: int) -> list[dict]:
    if not 1 <= steps <= 1000:
        raise ValueError("Invalid bounded step count")
    pairs = defaultdict(list)
    singles, missing = [], []
    for index, row in enumerate(rows):
        if row["question_pair_id"]:
            pairs[row["question_pair_id"]].append(index)
        elif row["target"] is None:
            missing.append(index)
        else:
            singles.append(index)
    by_language = {lang: {"ordinary": [], "strong": []} for lang in ("en", "id")}
    for key, indices in pairs.items():
        if len(indices) != 2 or {rows[i]["target"] for i in indices} != {0, 1}:
            raise ValueError(f"Broken pair {key}")
        first = rows[indices[0]]
        by_language[first["language"]]["strong" if first["level"] == 4 else "ordinary"].append(indices)
    if not singles or not missing or any(not pool for group in by_language.values() for pool in group.values()):
        raise ValueError("Curriculum pools are incomplete")
    rng = np.random.default_rng(seed)
    output = []
    for step in range(steps):
        stage = min(3, step * 4 // steps)
        selected_pairs = []
        for language in ("en", "id"):
            strong_count = (0, 1, 1, 2)[stage]
            kinds = ["ordinary"] * (3 - strong_count) + ["strong"] * strong_count
            for kind in kinds:
                pool = by_language[language][kind]
                selected_pairs.append(pool[int(rng.integers(len(pool)))])
        # Pair order can vary; pair members remain adjacent and indivisible.
        rng.shuffle(selected_pairs)
        extras = [singles[int(rng.integers(len(singles)))] for _ in range(4 if stage == 0 else 2)]
        if stage:
            extras += [missing[int(rng.integers(len(missing)))] for _ in range(2)]
        indexes = [index for pair in selected_pairs for index in pair] + extras
        if len(indexes) != 16:
            raise AssertionError("Expected six pairs and four controls")
        output.append({"stage": stage + 1, "pair_indices": selected_pairs,
                       "indexes": indexes, "language_pairs": {"en": 3, "id": 3}})
    return output


def verify_batch(rows: list[dict], item: dict) -> dict:
    indexes = item["indexes"]
    if len(indexes) != 16 or [i for pair in item["pair_indices"] for i in pair] != indexes[:12]:
        raise ValueError("A training batch separated question-pair members")
    for pair in item["pair_indices"]:
        first, second = (rows[index] for index in pair)
        if first["question_pair_id"] != second["question_pair_id"] or \
                first["context"] != second["context"] or first["answer"] == second["answer"]:
            raise ValueError("Invalid sampled question pair")
    return {"selected_pairs": len(item["pair_indices"]), "complete_pairs": len(item["pair_indices"]),
            "selected_rows": len(indexes)}
