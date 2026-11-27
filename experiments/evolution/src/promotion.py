"""Precommitted numerical gates and paired exact McNemar comparison."""
from __future__ import annotations

import math


def paired_p_value(base_rows: list[dict], candidate_rows: list[dict], split: str) -> float:
    baseline = {r["id"]: r for r in base_rows if r["split"] == split}
    candidate = {r["id"]: r for r in candidate_rows if r["split"] == split}
    if baseline.keys() != candidate.keys() or not baseline:
        raise ValueError("Paired evaluation rows differ")
    gain = sum(not baseline[k]["normalized_correct"] and candidate[k]["normalized_correct"] for k in baseline)
    loss = sum(baseline[k]["normalized_correct"] and not candidate[k]["normalized_correct"] for k in baseline)
    discordant = gain + loss
    if discordant == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(gain, loss) + 1)) / 2**discordant)


def decide(base: dict, candidate: dict, thresholds: dict,
           *, integrity: bool, training: dict, regressions_passed: bool) -> dict:
    b, c = base["summary"], candidate["summary"]
    checks = {}
    checks["validation_gain"] = c["validation"]["accuracy"] - b["validation"]["accuracy"] >= thresholds["minimum_validation_gain"]
    checks["validation_above_heuristic"] = c["validation"]["accuracy"] >= (
        c["validation"]["heuristic"] / c["validation"]["n"] + thresholds["minimum_above_heuristic"])
    checks["validation_paired_significance"] = paired_p_value(base["rows"], candidate["rows"], "validation") <= thresholds["paired_p_value_max"]
    checks["final_test_gain"] = c["test_id"]["accuracy"] - b["test_id"]["accuracy"] >= thresholds["minimum_test_gain"]
    checks["final_attribute_accuracy"] = c["test_id_attribute"]["accuracy"] >= thresholds["minimum_attribute_accuracy"]
    checks["final_paired_significance"] = paired_p_value(base["rows"], candidate["rows"], "test_id") <= thresholds["paired_p_value_max"]
    for language in ("en", "id"):
        checks[f"prose_{language}"] = candidate["prose"][language]["loss"] - base["prose"][language]["loss"] <= thresholds[f"maximum_{language}_prose_loss_increase"]
    checks["integrity"] = integrity
    checks["resource_limits"] = training["status"] == "complete" and training["peak_rss_bytes"] <= training["config"]["evolution"]["max_peak_ram_bytes"]
    checks["regressions"] = regressions_passed
    return {"decision": "promoted" if all(checks.values()) else "rejected",
            "checks": checks, "validation_p": paired_p_value(base["rows"], candidate["rows"], "validation"),
            "test_p": paired_p_value(base["rows"], candidate["rows"], "test_id"),
            "thresholds": thresholds}
