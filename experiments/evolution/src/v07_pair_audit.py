"""Stratified post-hoc description of frozen raw paired predictions."""
from __future__ import annotations

import json
from collections import defaultdict

from .common import ROOT, write_json
from .evaluator import wilson


def audit(run_id: str):
    folder = ROOT / "experiments" / run_id
    result = {}
    for label in ("baseline", "v06_a", "v06_b", "arm_a", "arm_b", "arm_c"):
        filename = ("baseline_validation.json" if label == "baseline" else
                    f"{label}_validation.json" if label.startswith("v06") else
                    f"{label}_validation_tests.json")
        rows = json.loads((folder / filename).read_text(encoding="utf-8"))["rows"]
        groups = defaultdict(list)
        for row in rows:
            if row["split"] == "validation" and row["question_pair_id"]:
                groups[row["question_pair_id"]].append(row)
        by_language = {}
        for language in ("en", "id"):
            pairs = [pair for pair in groups.values() if len(pair) == 2 and pair[0]["language"] == language]
            count = sum(all(row["normalized_correct"] for row in pair) for pair in pairs)
            changed = sum(pair[0]["normalized_output"] != pair[1]["normalized_output"] for pair in pairs)
            by_language[language] = {"pairs": len(pairs), "both_correct": count,
                                     "changed_answer": changed, "wilson_95": wilson(count, len(pairs))}
        result[label] = by_language
    destination = folder / "language_pair_audit.json"
    write_json(destination, result)
    return destination


if __name__ == "__main__":
    import sys
    print(audit(sys.argv[1]))
