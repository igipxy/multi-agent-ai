"""Retention-first candidate eligibility and sealed-confirmation decision."""
from __future__ import annotations


def eligible(baseline: dict, candidate: dict, training: dict, gates: dict,
             *, integrity: bool, regressions: bool) -> dict:
    summary = candidate["summary"]
    val = summary["validation"]
    pair = summary["validation_question_pairs"]
    strong = summary["validation_distractor"]
    answerable = summary["validation_answerable"]
    retention = {lang: candidate["prose"][lang]["loss"] - baseline["prose"][lang]["loss"]
                 for lang in ("en", "id")}
    checks = {
        "english_retention": retention["en"] <= gates["maximum_en_prose_loss_increase"],
        "indonesian_retention": retention["id"] <= gates["maximum_id_prose_loss_increase"],
        "complete_training": training["status"] == "complete",
        "memory": training["peak_rss_bytes"] <= gates["maximum_peak_ram_bytes"],
        "integrity": integrity,
        "regressions": regressions,
        "question_pairs": pair["accuracy"] >= gates["minimum_question_pair_accuracy"],
        "question_pair_lower_bound": pair["wilson_95"][0] >= gates["minimum_question_pair_wilson_lower"],
        "strong_distractors": strong["accuracy"] >= gates["minimum_strong_distractor_accuracy"],
        "answerable": answerable["accuracy"] >= gates["minimum_answerable_accuracy"],
        "above_first_attribute": val["correct"] / val["n"] -
            val["references"]["first_attribute"] / val["n"] >= gates["minimum_over_first_attribute"],
        "above_last_attribute": val["correct"] / val["n"] -
            val["references"]["last_attribute"] / val["n"] >= gates["minimum_over_last_attribute"],
        "not_unknown_prior": answerable["unknown_predictions"] / answerable["n"] <=
            gates["maximum_answerable_unknown_fraction"],
    }
    # Order matters: eligibility must reject language damage before ranking
    # high task scores. The caller never sees confirmation until selection.
    order = ("english_retention", "indonesian_retention", "complete_training", "memory",
             "integrity", "regressions", "question_pairs", "question_pair_lower_bound",
             "strong_distractors", "answerable", "above_first_attribute",
             "above_last_attribute", "not_unknown_prior")
    failures = [name for name in order if not checks[name]]
    return {"eligible": not failures, "first_failure": failures[0] if failures else None,
            "failures": failures, "checks": checks, "prose_loss_increase": retention}


def select(baseline: dict, candidates: dict[str, dict], training: dict[str, dict],
           gates: dict, *, integrity: bool, regressions: bool) -> dict:
    judgments = {name: eligible(baseline, result, training[name], gates,
                                integrity=integrity, regressions=regressions)
                 for name, result in candidates.items()}
    qualified = [name for name in candidates if judgments[name]["eligible"]]
    chosen = max(qualified, key=lambda name: (
        candidates[name]["summary"]["validation_question_pairs"]["accuracy"],
        candidates[name]["summary"]["validation_distractor"]["accuracy"],
        candidates[name]["inference_tokens_per_second_median"])) if qualified else None
    return {"selected": chosen, "judgments": judgments, "confirmation_opened": False,
            "rule": "retention and integrity first; then question pairs, distractors, inference"}


def confirm(result: dict, gates: dict) -> dict:
    summary = result["summary"]
    checks = {"question_pairs": summary["confirmation_question_pairs"]["accuracy"] >=
              gates["minimum_confirmation_question_pair_accuracy"],
              "strong_distractors": summary["confirmation_distractor"]["accuracy"] >=
              gates["minimum_confirmation_distractor_accuracy"],
              "answerable": summary["confirmation_answerable"]["accuracy"] >=
              gates["minimum_confirmation_answerable_accuracy"]}
    return {"decision": "promoted" if all(checks.values()) else "rejected", "checks": checks}
