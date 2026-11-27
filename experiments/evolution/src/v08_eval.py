"""Forced-choice answer ranking, separate from open-ended greedy generation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .common import write_json
from .dataset_verifier import read_split
from .evaluator import wilson
from .student_adapter import batch, encode_rows, load_trained
from .v08_contrast import sequence_log_probability
from .v08_train import negative_rows


@torch.no_grad()
def evaluate(checkpoint: Path, foundation: Path, dataset: Path,
             output: Path, *, splits: tuple[str, ...]) -> dict:
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(8)
    loaded = load_trained(checkpoint, foundation)
    loaded.model.eval()
    raw = []
    for split in splits:
        rows = [row for row in read_split(dataset, split) if row["question_pair_id"]]
        encoded = encode_rows(rows, loaded.tokenizer, loaded.model.config.context_length)
        negatives = {index: encode_rows([row], loaded.tokenizer,
                                       loaded.model.config.context_length)[0]
                     for index, row in negative_rows(rows).items()}
        by_group = {}
        for index, row in enumerate(rows):
            by_group.setdefault(row["question_pair_id"], []).append(index)
        for group_id, pair in by_group.items():
            if len(pair) != 2:
                raise ValueError("Incomplete ranked pair")
            x, y = batch(encoded, np.array(pair))
            nx, ny = batch([negatives[index] for index in pair], np.arange(2))
            positive_logits, _ = loaded.model(x)
            negative_logits, _ = loaded.model(nx)
            positive = sequence_log_probability(positive_logits, y)
            negative = sequence_log_probability(negative_logits, ny)
            margins = (positive - negative).tolist()
            raw.append({"group_id": group_id, "split": split, "language": rows[pair[0]]["language"],
                        "row_ids": [rows[index]["id"] for index in pair],
                        "positive_answers": [rows[index]["answer"] for index in pair],
                        "negative_answers": [rows[pair[1]]["answer"], rows[pair[0]]["answer"]],
                        "margins": margins, "both_ranked_correctly": all(value > 0 for value in margins)})
    summary = {}
    for split in splits:
        for language in ("all", "en", "id"):
            subset = [row for row in raw if row["split"] == split and
                      (language == "all" or row["language"] == language)]
            if subset:
                count = sum(row["both_ranked_correctly"] for row in subset)
                margins = [value for row in subset for value in row["margins"]]
                summary[f"{split}_{language}"] = {"pairs": len(subset), "both_correct": count,
                    "pair_accuracy": count / len(subset), "wilson_95": wilson(count, len(subset)),
                    "individual_rank_correct": sum(value > 0 for value in margins),
                    "individual_n": len(margins), "mean_margin": sum(margins) / len(margins)}
    result = {"checkpoint": str(checkpoint), "definition": "mean answer-token log P positive minus negative",
              "summary": summary, "rows": raw}
    write_json(output, result)
    return result
