"""Validation-only question swap: same context, target the distractor instead."""
from __future__ import annotations

import json
from pathlib import Path

from .common import ROOT, write_json
from .dataset_generator import COLORS, OBJECTS
from .dataset_verifier import read_split
from .evaluator import normalize
from .student_adapter import load_trained
from .v06_eval import prompt_for


def swapped_question(row: dict) -> tuple[str, str]:
    if row["level"] != 3:
        raise ValueError("Question swap requires a two-fact row")
    facts = row["facts"]
    if row["language"] == "en":
        return f"What color is {facts['other']}'s {OBJECTS[facts['other_object']][0]}?", COLORS[facts["other_color"]][0]
    return f"Apa warna {OBJECTS[facts['other_object']][1]} milik {facts['other']}?", COLORS[facts["other_color"]][1]


def run(checkpoints: dict[str, Path], foundation: Path, dataset: Path, output: Path) -> dict:
    import torch
    from tinylm.src.generate import generate_text
    torch.set_num_threads(8)
    cases = [row for row in read_split(dataset, "validation") if row["level"] == 3 and row["variant"] == 0]
    results = {}
    for name, checkpoint in checkpoints.items():
        loaded = load_trained(checkpoint, foundation)
        raw = []
        for row in cases:
            replacement, answer = swapped_question(row)
            changed = {**row, "question": replacement}
            original = generate_text(loaded, prompt_for(row), greedy=True, max_new_tokens=12, stop_on_eod=True)["generated_text"]
            alternate = generate_text(loaded, prompt_for(changed), greedy=True, max_new_tokens=12, stop_on_eod=True)["generated_text"]
            raw.append({"id": row["id"], "context": row["context"],
                        "question_original": row["question"], "expected_original": row["answer"],
                        "raw_original": original, "question_swapped": replacement,
                        "expected_swapped": answer, "raw_swapped": alternate,
                        "changed_output": normalize(original) != normalize(alternate),
                        "both_correct": normalize(original) == normalize(row["answer"]) and
                        normalize(alternate) == normalize(answer)})
        results[name] = {"n": len(raw), "changed": sum(x["changed_output"] for x in raw),
                         "both_correct": sum(x["both_correct"] for x in raw), "rows": raw}
    write_json(output, results)
    return results


if __name__ == "__main__":
    run_dir = ROOT / "experiments/v06-grounded-20261013-a"
    foundation = (ROOT / "../tinylm/data/processed/v03_miracl_20190201_20261012_c/manifest.json").resolve()
    data = ROOT / "datasets/generated/v06-grounded-20261013-a"
    checkpoints = {
        "v05_rejected": ROOT / "experiments/evolution-v05-cycle-20261013-a/training/step_000120.pt",
        "v06_task_only": run_dir / "arm_a_task_only/step_000240.pt",
        "v06_task_prose": run_dir / "arm_b_task_prose/step_000240.pt",
    }
    result = run(checkpoints, foundation, data, run_dir / "question_swap_probe.json")
    print(json.dumps({key: {k: v for k, v in value.items() if k != "rows"} for key, value in result.items()}, indent=2))
