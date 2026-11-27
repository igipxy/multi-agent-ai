"""Audit how prose substitution changed within-batch pair completeness."""
from __future__ import annotations

from collections import Counter

from .common import ROOT, read_yaml, write_json
from .dataset_verifier import read_split
from .v07_train import sampling_plan


def audit(run_id: str):
    config = read_yaml(ROOT / "configs" / "v07_experiment.yaml")
    if config["id"] != run_id:
        raise ValueError("Run configuration differs from saved experiment")
    rows = read_split(ROOT / "datasets" / "generated" / run_id, "train")
    plan, _ = sampling_plan(rows, int(config["steps_per_arm"]), int(config["train_seed"]))
    result = {}
    for label, count in (("a", 16), ("b", 12), ("c", 14)):
        complete = paired = 0
        for batch in plan:
            counts = Counter(rows[index]["question_pair_id"] for index in batch[:count]
                             if rows[index]["question_pair_id"])
            complete += sum(number // 2 * 2 for number in counts.values())
            paired += sum(counts.values())
        result[label] = {"selected_question_pair_rows": paired,
                         "rows_with_partner_in_same_batch": complete,
                         "fraction": complete / paired}
    path = ROOT / "experiments" / run_id / "pair_coverage_audit.json"
    write_json(path, result)
    return path


if __name__ == "__main__":
    import sys
    print(audit(sys.argv[1]))
