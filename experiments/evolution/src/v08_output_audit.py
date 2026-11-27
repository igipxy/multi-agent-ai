"""Descriptive audits of saved v0.8 predictions; never used for selection."""
from __future__ import annotations

import json
from collections import defaultdict

from .common import ROOT, write_json
from .v07_exact_audit import exact_answer


def audit(run_id: str):
    folder = ROOT / "experiments" / run_id
    result = {}
    for label, filename in (("baseline", "baseline_free.json"),
                            ("a", "arm_a_free.json"), ("b", "arm_b_free.json")):
        rows = json.loads((folder / filename).read_text(encoding="utf-8"))["rows"]
        groups = defaultdict(list)
        exact = defaultdict(lambda: {"correct": 0, "n": 0})
        for row in rows:
            key = (row["split"], row["language"])
            exact[key]["n"] += 1
            exact[key]["correct"] += int(exact_answer(row["raw_output"], row["expected"]))
            if row["split"] == "validation" and row.get("question_pair_id"):
                groups[(row["language"], row["question_pair_id"])].append(row)
        pairs = defaultdict(lambda: {"both_correct": 0, "both_exact": 0,
                                     "changed_answer": 0, "n": 0})
        for (language, _), members in groups.items():
            if len(members) != 2:
                raise ValueError(f"incomplete saved validation pair: {members}")
            item = pairs[language]
            item["n"] += 1
            item["both_correct"] += int(all(r["normalized_correct"] for r in members))
            item["both_exact"] += int(all(exact_answer(r["raw_output"], r["expected"])
                                          for r in members))
            item["changed_answer"] += int(members[0]["normalized_output"] !=
                                          members[1]["normalized_output"])
        result[label] = {
            "exact_by_split_language": {f"{split}_{language}": count
                                        for (split, language), count in sorted(exact.items())},
            "validation_question_pairs_by_language": dict(pairs),
        }
    payload = {"definition": "Exact removes only the generated <|endofdoc|> protocol terminator; "
               "case, whitespace and punctuation remain unchanged. Descriptive post-training audit, "
               "not a promotion metric.", "models": result}
    destination = folder / "output_audit.json"
    write_json(destination, payload)
    return destination


if __name__ == "__main__":
    import sys
    print(audit(sys.argv[1]))
