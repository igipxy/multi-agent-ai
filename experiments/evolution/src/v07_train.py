"""Precommitted paired-question curriculum for bounded v0.7 CPU runs."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def sampling_plan(rows: list[dict], steps: int, seed: int) -> tuple[list[list[int]], list[dict]]:
    if not 1 <= steps <= 1000:
        raise ValueError("Invalid bounded step count")
    pairs: dict[str, list[int]] = defaultdict(list)
    singles, missing = [], []
    for index, row in enumerate(rows):
        if row.get("question_pair_id"):
            pairs[row["question_pair_id"]].append(index)
        elif row["target"] is None:
            missing.append(index)
        elif row["level"] == 1 or row.get("track") == "qwen-assisted-verified":
            singles.append(index)
    ordinary = [pair for pair in pairs.values() if len(pair) == 2 and rows[pair[0]]["level"] != 4]
    strong = [pair for pair in pairs.values() if len(pair) == 2 and rows[pair[0]]["level"] == 4]
    if not ordinary or not strong or not singles or not missing:
        raise ValueError("Incomplete paired curriculum")
    rng = np.random.default_rng(seed)
    plan, stages = [], []
    for step in range(steps):
        stage = min(3, step * 4 // steps)
        # Each pair appears together so changing only the question is a
        # supervised contrast, rather than two unrelated random examples.
        strong_count = (0, 1, 2, 3)[stage]
        task_pairs = [ordinary[int(rng.integers(len(ordinary)))] for _ in range(6 - strong_count)]
        task_pairs += [strong[int(rng.integers(len(strong)))] for _ in range(strong_count)]
        chosen = [index for pair in task_pairs for index in pair]
        chosen += [singles[int(rng.integers(len(singles)))] for _ in range(4 if stage == 0 else 2)]
        if stage:
            chosen += [missing[int(rng.integers(len(missing)))] for _ in range(2)]
        rng.shuffle(chosen)
        if len(chosen) != 16:
            raise AssertionError("Curriculum batch must have 16 examples")
        plan.append(chosen)
        stages.append({"step": step + 1, "stage": stage + 1, "strong_pairs": strong_count,
                       "missing_rows": 0 if stage == 0 else 2})
    return plan, stages
