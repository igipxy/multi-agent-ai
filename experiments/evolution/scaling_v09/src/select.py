"""Predeclared validation-first scaling decision; never deploy a checkpoint."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.tinylm.src.tokenizer import file_sha256
from .study import ROOT, atomic_json, settings


def select() -> dict:
    raw, _, _ = settings()
    trains = {}
    validations = {}
    for name in raw["models"]:
        run = ROOT / "checkpoints" / f"{raw['id']}-balanced-{name}"
        trains[name] = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        validations[name] = json.loads((ROOT / "evaluations" / name / "summary.json").read_text(encoding="utf-8"))
        if (trains[name]["status"] != "complete" or trains[name]["processed_tokens"] != 99_840 or
                file_sha256(Path(trains[name]["checkpoint"])) !=
                trains[name]["checkpoint_sha256"]):
            raise ValueError(f"Incomplete or changed checkpoint: {name}")
    reference = validations["5m"]
    rules = raw["model_selection"]
    eligible = {}
    for name in ("20m", "50m"):
        current = validations[name]
        prose_wins = all(current["validation_prose"][language]["loss"] <
                         reference["validation_prose"][language]["loss"]
                         for language in ("en", "id"))
        context_wins = (current["validation_context"]["validation_question_pairs"]["both_correct"] >
                        reference["validation_context"]["validation_question_pairs"]["both_correct"])
        time_ratio = trains[name]["training_seconds"] / trains["5m"]["training_seconds"]
        speed_ratio = (reference["inference_tokens_per_second_median"] /
                       current["inference_tokens_per_second_median"])
        eligible[name] = {"both_language_loss_better": prose_wins, "question_pairs_better": context_wins,
                          "training_time_ratio": time_ratio, "inference_time_ratio": speed_ratio,
                          "practically_eligible": prose_wins and context_wins and
                          time_ratio <= rules["max_practical_training_time_multiplier"] and
                          speed_ratio <= rules["max_practical_inference_time_multiplier"]}
    winner = "5m" if not any(item["practically_eligible"] for item in eligible.values()) else min(
        (name for name, item in eligible.items() if item["practically_eligible"]),
        key=lambda name: sum(validations[name]["validation_prose"][language]["loss"]
                             for language in ("en", "id")))
    result = {"validation_selection": winner, "new_model_recommended": winner != "5m",
              "candidates": eligible, "finalized_before_test": True,
              "context_confirmation_opened": False, "desktop_deployment": False}
    atomic_json(ROOT / "evaluations" / "selection.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(select(), indent=2))
