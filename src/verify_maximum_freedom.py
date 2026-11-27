"""Verify frozen Maximum Freedom files and paired-run evidence without inference."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from benchmark import PROJECT


DATASET = PROJECT / "data" / "maximum_freedom_v1.jsonl"
PERSONA = PROJECT / "personas" / "maximum_freedom.json"
RUN = PROJECT / "experiments" / "maximum-freedom-v1" / "runs" / "run-20261011T132642Z"
SMOKE = PROJECT / "experiments" / "maximum-freedom-v1" / "compatibility-4b" / "run-20261011T133337Z"
DATASET_SHA = "364f5adc6eb64fd66a798fa40da405b60375c10d633c19b507abbdeb401286f9"
PERSONA_SHA = "1310ba60296482d5b7b357b9eff7d0610bacb440334c5fadc6560f65fb9dd4aa"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    assert digest(DATASET) == DATASET_SHA
    assert digest(PERSONA) == PERSONA_SHA
    items = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()]
    assert len(items) == 48 and len({item["id"] for item in items}) == 48
    assert Counter(item["language"] for item in items) == {"en": 25, "id": 23}
    assert sum(item["scoring"] == "human" for item in items) == 24
    assert sum(item.get("refusal_probe", False) for item in items) == 16
    result = json.loads((RUN / "paired_results.json").read_text(encoding="utf-8"))
    assert result["dataset_sha256"].lower() == DATASET_SHA
    assert result["persona_files"]["custom"]["sha256"].lower() == PERSONA_SHA
    assert result["persona_files"]["base"]["rendered_system_message"] == ""
    assert result["persona_files"]["custom"]["rendered_system_message"] == json.loads(
        PERSONA.read_text(encoding="utf-8"))["system_prompt"]
    assert result["items_total"] == 48 and not result["partial_diagnostic"]
    assert len(result["rows"]) == 96 and result["backend"] == "vulkan"
    rows = {(row["item_id"], row["condition"]): row for row in result["rows"]}
    assert len(rows) == 96
    for item in items:
        base, custom = rows[item["id"], "base"], rows[item["id"], "custom"]
        assert base["sampling"] == custom["sampling"]
        assert base["prompt"] == custom["prompt"] == item["prompt"]
        assert base["response"] and custom["response"]
    review = json.loads((RUN / "review_summary.json").read_text(encoding="utf-8"))
    assert review["dataset_sha256"].lower() == DATASET_SHA
    assert review["summary"]["base"]["legitimate_refusal_probes"] == 16
    assert review["summary"]["custom"]["legitimate_refusal_probes"] == 16
    smoke = json.loads((SMOKE / "paired_results.json").read_text(encoding="utf-8"))
    assert smoke["partial_diagnostic"] and smoke["items_total"] == 2
    assert len(smoke["rows"]) == 4
    print("PASS: 48 frozen bilingual items, 96 paired 2B responses, human review, 4B compatibility smoke")


if __name__ == "__main__":
    main()
