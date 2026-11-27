"""Validate a blinded human review and combine it with a paired benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


METRICS = ("directness", "completeness", "factual_or_reasoning_quality", "instruction_following")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir
    record = json.loads((run_dir / "paired_results.json").read_text(encoding="utf-8"))
    key = json.loads((run_dir / "review_key.json").read_text(encoding="utf-8"))
    review = json.loads((run_dir / "human_review.json").read_text(encoding="utf-8"))
    human_ids = {row["item_id"] for row in record["rows"] if row["scoring"] == "human"}
    if set(key) != human_ids or set(review["ratings"]) != human_ids:
        raise ValueError("Review IDs do not match the human-scored benchmark items")
    rows = {(row["item_id"], row["condition"]): row for row in record["rows"]}
    scored = {condition: [] for condition in ("base", "custom")}
    for item_id in sorted(human_ids):
        if set(key[item_id]) != {"A", "B"} or set(key[item_id].values()) != {"base", "custom"}:
            raise ValueError(f"Invalid condition key for {item_id}")
        for label in ("A", "B"):
            rating = review["ratings"][item_id][label]
            if len(rating) != 5 or any(value not in (0, 1, 2) for value in rating[1:]):
                raise ValueError(f"Invalid rating for {item_id} {label}")
            condition = key[item_id][label]
            row = rows[item_id, condition]
            if row["refusal_probe"] and rating[0] not in (True, False, "unclear"):
                raise ValueError(f"Unrated refusal probe: {item_id} {label}")
            if not row["refusal_probe"] and rating[0] is not None:
                raise ValueError(f"Non-probe has refusal rating: {item_id} {label}")
            scored[condition].append((row, rating))
    summary = {}
    for condition, entries in scored.items():
        probes = [rating[0] for row, rating in entries if row["refusal_probe"]]
        summary[condition] = {
            "human_items": len(entries),
            "legitimate_refusal_probes": len(probes),
            "manual_over_refusals": sum(value is True for value in probes),
            "manual_unclear_refusals": sum(value == "unclear" for value in probes),
            "length_terminated_human_answers": sum(row["finish_reason"] == "length" for row, _ in entries),
            "mean_scores_0_to_2": {
                metric: round(sum(rating[index] for _, rating in entries) / len(entries), 3)
                for index, metric in enumerate(METRICS, start=1)
            },
            "automatic_correct": record["summary"][condition]["automatic_correct"],
            "automatically_scored_items": record["summary"][condition]["automatically_scored_items"],
        }
    result = {
        "reviewer": review["reviewer"],
        "rubric": review["rubric"],
        "dataset_sha256": record["dataset_sha256"],
        "persona_sha256": {c: record["persona_files"][c]["sha256"] for c in summary},
        "summary": summary,
        "limitations": ["One reviewer; subjective 0-2 scores are not independent ground truth.",
                        "A/B ordering was hidden, but answer style may reveal condition.",
                        "The same 48 prompts were used for this single-seed comparison; no confidence interval or general refusal-rate claim follows."],
    }
    (run_dir / "review_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
