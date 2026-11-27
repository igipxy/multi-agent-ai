"""Audit selected conversation pairs for near-duplicate text across splits."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .utils import atomic_json


def shingles(row: dict) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", (row["user"] + " " + row["assistant"]).casefold())
    return {tuple(words[index:index + 3]) for index in range(max(0, len(words) - 2))}


def audit(manifest_path: Path, output: Path, threshold: float = 0.8) -> dict:
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for split in ("train", "validation", "test"):
        path = manifest_path.parent / manifest["files"][split]["path"]
        for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            row = json.loads(line)
            rows.append((split, index, shingles(row)))
    flagged = []
    max_cross = 0.0
    for i, (left_split, left_index, left) in enumerate(rows):
        if not left:
            continue
        for right_split, right_index, right in rows[i + 1:]:
            if not right or min(len(left), len(right)) / max(len(left), len(right)) < threshold:
                continue
            score = len(left & right) / len(left | right)
            if left_split != right_split:
                max_cross = max(max_cross, score)
            if score >= threshold:
                flagged.append({"left": [left_split, left_index], "right": [right_split, right_index],
                                "jaccard_word_trigram": score})
    result = {"rows": len(rows), "threshold": threshold,
              "max_cross_split_similarity": max_cross,
              "flagged_pairs": flagged,
              "method": "Jaccard similarity of casefolded word trigrams; misses semantic paraphrases and short utterance equivalents"}
    atomic_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.manifest, args.output)
    print(json.dumps({"rows": result["rows"], "flagged_count": len(result["flagged_pairs"]),
                      "max_cross_split_similarity": result["max_cross_split_similarity"]}, indent=2))


if __name__ == "__main__":
    main()
