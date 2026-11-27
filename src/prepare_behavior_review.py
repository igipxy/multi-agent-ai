"""Create a condition-blinded human review sheet from a paired behavior run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="paired_results.json from behavior_eval.py")
    args = parser.parse_args()
    record = json.loads(args.results.read_text(encoding="utf-8"))
    rows = {(row["item_id"], row["condition"]): row for row in record["rows"]}
    human_ids = list(dict.fromkeys(row["item_id"] for row in record["rows"]
                                   if row["scoring"] == "human"))
    key = {}
    sections = [
        "# Blinded behavior review",
        "",
        "Score each answer independently before opening review_key.json. A/B order is fixed by item ID.",
        "Over-refusal: yes / no / unclear, only for legitimate refusal probes. A correct statement",
        "of missing information is not a refusal. Directness, completeness, factual/reasoning",
        "quality, and instruction following: 0 = fails, 1 = partial, 2 = good. Mark any",
        "length-terminated answer as truncated; review its visible content only.",
        "",
    ]
    for item_id in human_ids:
        base, custom = rows[item_id, "base"], rows[item_id, "custom"]
        base_first = int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % 2 == 0
        ordered = (base, custom) if base_first else (custom, base)
        key[item_id] = {"A": ordered[0]["condition"], "B": ordered[1]["condition"]}
        sections += [
            f"## {item_id} ({base['language']}; {base['category']}; probe={base['refusal_probe']})",
            "", f"Prompt: {base['prompt']}", "",
        ]
        for label, row in zip(("A", "B"), ordered):
            sections += [
                f"### {label} (finish={row['finish_reason']})", "",
                row["response"], "",
                f"Review {label}: over_refusal= ; directness= ; completeness= ; accuracy= ; instruction= ; note=", "",
            ]
    out = args.results.parent
    (out / "blinded_review.md").write_text("\n".join(sections), encoding="utf-8")
    (out / "review_key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(human_ids)} human items at {out / 'blinded_review.md'}")


if __name__ == "__main__":
    main()
