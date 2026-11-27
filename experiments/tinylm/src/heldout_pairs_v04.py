"""Score only target object-color pairs actually reserved before training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .context_v04 import load_split
from .utils import atomic_json


def audit(data_dir: Path, evaluations: list[Path], output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    cases = load_split(data_dir, "test_combinations")
    result = {}
    for path in evaluations:
        rows = [row for row in json.loads(path.read_text(encoding="utf-8"))["rows"]
                if row["split"] == "test_combinations"]
        if len(rows) != len(cases):
            raise ValueError("Evaluation and frozen split lengths differ")
        for case, row in zip(cases, rows):
            if case["context"] != row["context"] or case["question"] != row["question"]:
                raise ValueError("Evaluation order or dataset does not match frozen cases")
        result[path.name] = {}
        for task in ("color", "owner"):
            for language in ("all", "en", "id"):
                selected = [(case, row) for case, row in zip(cases, rows)
                            if case["heldout_pair"] and case["task"] == task
                            and (language == "all" or case["language"] == language)]
                result[path.name][f"{task}_{language}"] = {
                    "correct": sum(row["metrics"]["normalized"] for _, row in selected),
                    "n": len(selected),
                    "last_color": sum(row["last_color_correct"] for _, row in selected)}
    atomic_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--evaluations", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.data_dir, args.evaluations, args.output), indent=2))


if __name__ == "__main__":
    main()
