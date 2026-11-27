"""Predeclared exact-answer audit: remove only the generated document terminator."""
from __future__ import annotations

import json
from pathlib import Path

from .common import ROOT, write_json


def exact_answer(raw: str, expected: str) -> bool:
    return raw.split("<|endofdoc|>", 1)[0] == expected


def audit(run_id: str) -> Path:
    directory = ROOT / "experiments" / run_id
    paths = [directory / "baseline_validation.json", directory / "v06_a_validation.json",
             directory / "v06_b_validation.json"]
    paths += [directory / f"arm_{arm}_validation_tests.json" for arm in ("a", "b", "c")]
    paths += [directory / "selected_confirmation.json"] if (directory / "selected_confirmation.json").exists() else []
    output = {}
    for path in paths:
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        by_split = {}
        for split in sorted({row["split"] for row in rows}):
            group = [row for row in rows if row["split"] == split]
            by_split[split] = {"n": len(group), "correct": sum(exact_answer(row["raw_output"], row["expected"])
                                                            for row in group)}
        output[path.name] = by_split
    destination = directory / "exact_answer_audit.json"
    write_json(destination, {"definition": "Remove only <|endofdoc|>; preserve case, whitespace, punctuation",
                             "results": output})
    return destination


if __name__ == "__main__":
    import sys
    print(audit(sys.argv[1]))
