"""Audit saved raw outputs for invalid answers and repeated generated tokens."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .context_v04 import COLORS, NAMES, UNSEEN_NAMES
from .evaluate_context_v04 import normalize
from .utils import atomic_json

VALID = {normalize(word) for pair in COLORS for word in pair} | {
    normalize(name) for name in NAMES + UNSEEN_NAMES} | {"unknown", "tidak diketahui"}


def audit(paths: list[Path], output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    result = {}
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = []
        for row in data["rows"]:
            tokens = row["generated_ids"]
            rows.append({"split": row["split"], "invalid": normalize(row["raw_output"]) not in VALID,
                         "empty": not normalize(row["raw_output"]),
                         "three_identical_tokens": any(tokens[i] == tokens[i+1] == tokens[i+2]
                                                       for i in range(len(tokens)-2))})
        result[path.name] = {split: {"n": len(group),
            **{key: sum(r[key] for r in group) for key in
               ("invalid", "empty", "three_identical_tokens")}}
            for split in sorted({row["split"] for row in rows})
            for group in [[row for row in rows if row["split"] == split]]}
    atomic_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.inputs, args.output), indent=2))


if __name__ == "__main__":
    main()
