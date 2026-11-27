"""Predeclared integrity and retention gates before grounding-based ranking."""
from __future__ import annotations


def eligible(baseline: dict, free: dict, ranked: dict, training: dict, gates: dict,
             *, integrity: bool, regressions: bool) -> dict:
    summary = free["summary"]
    validation = summary["validation"]
    pair = summary["validation_question_pairs"]
    ranking = ranked["summary"]["validation_all"]
    prose_delta = {language: free["prose"][language]["loss"] - baseline["prose"][language]["loss"]
                   for language in ("en", "id")}
    checks = {
        "integrity": integrity,
        "complete_training": training["status"] == "complete" and training["pair_completeness"] == 1,
        "memory": training["peak_rss_bytes"] <= gates["maximum_peak_ram_bytes"],
        "regressions": regressions,
        "english_retention": prose_delta["en"] <= gates["maximum_en_prose_loss_increase"],
        "indonesian_retention": prose_delta["id"] <= gates["maximum_id_prose_loss_increase"],
        "question_pairs": pair["accuracy"] >= gates["minimum_question_pair_accuracy"],
        "question_pairs_wilson": pair["wilson_95"][0] >= gates["minimum_question_pair_wilson_lower"],
        "strong_distractors": summary["test_distractors_answerable"]["accuracy"] >=
            gates["minimum_strong_distractor_accuracy"],
        "answerable": summary["validation_answerable"]["accuracy"] >= gates["minimum_answerable_accuracy"],
        "ranking_pairs": ranking["pair_accuracy"] >= gates["minimum_ranking_pair_accuracy"],
        "ranking_margin": ranking["mean_margin"] >= gates["minimum_ranking_margin"],
        "above_first": validation["accuracy"] - validation["references"]["first_attribute"] /
            validation["n"] >= gates["minimum_over_first_attribute"],
        "above_last": validation["accuracy"] - validation["references"]["last_attribute"] /
            validation["n"] >= gates["minimum_over_last_attribute"],
        "not_unknown_prior": summary["validation_answerable"]["unknown_predictions"] /
            summary["validation_answerable"]["n"] <= gates["maximum_answerable_unknown_fraction"],
    }
    order = ("integrity", "complete_training", "memory", "regressions", "english_retention",
             "indonesian_retention", "question_pairs", "question_pairs_wilson", "strong_distractors",
             "answerable", "ranking_pairs", "ranking_margin", "above_first", "above_last",
             "not_unknown_prior")
    failures = [name for name in order if not checks[name]]
    return {"eligible": not failures, "first_failure": failures[0] if failures else None,
            "failures": failures, "checks": checks, "prose_loss_increase": prose_delta}


def select(baseline: dict, free: dict, ranked: dict, training: dict, gates: dict,
           *, integrity: bool, regressions: bool) -> dict:
    judgments = {name: eligible(baseline, free[name], ranked[name], training[name], gates,
                                integrity=integrity, regressions=regressions)
                 for name in ("a", "b")}
    qualified = [name for name in ("a", "b") if judgments[name]["eligible"]]
    selected = max(qualified, key=lambda name: (free[name]["summary"]["validation_question_pairs"]["accuracy"],
                                               free[name]["summary"]["test_distractors_answerable"]["accuracy"],
                                               free[name]["inference_tokens_per_second_median"])) if qualified else None
    return {"selected": selected, "judgments": judgments,
            "rule": "integrity, retention, free-generation grounding, ranking, then tie-breakers"}


def confirm(free: dict, ranked: dict, gates: dict) -> dict:
    summary = free["summary"]
    checks = {"question_pairs": summary["confirmation_question_pairs"]["accuracy"] >=
              gates["minimum_confirmation_question_pair_accuracy"],
              "strong_distractors": summary["confirmation_distractor"]["accuracy"] >=
              gates["minimum_confirmation_distractor_accuracy"],
              "answerable": summary["confirmation_answerable"]["accuracy"] >=
              gates["minimum_confirmation_answerable_accuracy"],
              "ranking_pairs": ranked["summary"]["confirmation_all"]["pair_accuracy"] >=
              gates["minimum_confirmation_ranking_pair_accuracy"]}
    return {"decision": "promoted" if all(checks.values()) else "rejected", "checks": checks}
