"""Exactly one bounded paired CE-versus-contrast experiment."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .common import ROOT, read_yaml, sha256, utc_now, write_json
from .dataset_verifier import read_split
from .model_registry import ModelRegistry
from .student_adapter import validate_checkpoint
from .v06_run import regressions
from .v07_eval import evaluate as evaluate_free
from .v08_data import build, verify
from .v08_eval import evaluate as evaluate_ranking
from .v08_sampler import plan, verify_batch
from .v08_selection import confirm, select
from .v08_train import train

CONFIG = ROOT / "configs" / "v08_experiment.yaml"
GATES = ROOT / "configs" / "v08_promotion.yaml"


def run() -> dict:
    config, gates = read_yaml(CONFIG), read_yaml(GATES)
    identifier = config["id"]
    if not identifier.startswith("v08-") or any(char in identifier for char in "\\/:"):
        raise ValueError("Invalid versioned ID")
    if int(config["steps_per_arm"]) > 1000 or float(config["max_seconds_per_arm"]) >= 900 or \
            int(config["batch_size"]) != 16 or int(config["cpu_threads"]) != 8 or \
            float(config["prose_ratio"]) != .25 or float(config["contrast_weight_a"]) != 0 or \
            float(config["contrast_weight_b"]) != .5:
        raise ValueError("Unreviewed or unapproved experiment parameters")
    run_dir = ROOT / "experiments" / identifier
    data_dir = ROOT / "datasets" / "generated" / identifier
    if run_dir.exists() or data_dir.exists():
        raise FileExistsError("Versioned v0.8 experiment already exists")
    run_dir.mkdir(parents=True)
    history = []
    def state(value: str) -> None:
        history.append({"state": value, "at": utc_now()})
        write_json(run_dir / "state.json", {"state": value, "history": history,
                   "config_sha256": sha256(CONFIG), "gates_sha256": sha256(GATES)}, replace=True)
    source = (ROOT / config["source_checkpoint"]).resolve()
    foundation = (ROOT / config["foundation_manifest"]).resolve()
    try:
        state("PREPARING_DATA")
        source_hash = sha256(source)
        validate_checkpoint(source, foundation)
        build(data_dir, train_groups=int(config["train_groups"]),
              validation_groups=int(config["validation_groups"]), test_groups=int(config["test_groups"]),
              train_seed=int(config["train_seed"]), evaluation_seed=int(config["evaluation_seed"]))
        audit = verify(data_dir)
        write_json(run_dir / "frozen_before_training.json", {
            "created_utc": utc_now(), "pair_manifest_sha256": audit["pair_manifest_sha256"],
            "row_manifest_sha256": audit["rows"]["manifest_sha256"],
            "splits": {name: value["sha256"] for name, value in audit["splits"].items()},
            "config_sha256": sha256(CONFIG), "gates_sha256": sha256(GATES), "confirmation_sealed": True})
        rows = read_split(data_dir, "train")
        schedule = plan(rows, int(config["steps_per_arm"]), int(config["train_seed"]))
        if any(verify_batch(rows, item)["complete_pairs"] != 6 for item in schedule):
            raise ValueError("Incomplete training pair")
        write_json(run_dir / "schedule.json", {"steps": len(schedule), "pairs_per_step": 6,
                   "english_pairs_per_step": 3, "indonesian_pairs_per_step": 3,
                   "plan_sha256": __import__("hashlib").sha256(json.dumps(schedule).encode()).hexdigest(),
                   "stages": [item["stage"] for item in schedule]})
        state("BASELINE")
        baseline = evaluate_free(source, foundation, data_dir, run_dir / "baseline_free.json",
                                 splits=("validation",))
        baseline_rank = evaluate_ranking(source, foundation, data_dir,
                                         run_dir / "baseline_ranking.json", splits=("validation",))
        state("SMOKE_AND_BUDGET")
        smoke_schedule = plan(rows, 5, int(config["train_seed"]))
        common = {"source": source, "foundation": foundation, "dataset": data_dir,
                  "seed": int(config["train_seed"]), "lr": float(config["learning_rate"]),
                  "max_seconds": float(config["max_seconds_per_arm"]), "prose_ratio": .25}
        smoke_a = train(**common, run_dir=run_dir / "smoke_a", plan=smoke_schedule,
                        steps=5, contrast_weight=0.)
        smoke_b = train(**common, run_dir=run_dir / "smoke_b", plan=smoke_schedule,
                        steps=5, contrast_weight=.5)
        if any(item["status"] != "complete" for item in (smoke_a, smoke_b)):
            raise RuntimeError("Pretraining smoke did not complete")
        estimated = {label: item["duration_seconds"] / 5 * int(config["steps_per_arm"]) * 2
                     for label, item in (("a", smoke_a), ("b", smoke_b))}
        budget = {"measured_smoke_seconds": {"a": smoke_a["duration_seconds"],
                                               "b": smoke_b["duration_seconds"]},
                  "conservative_estimated_seconds_per_arm": estimated,
                  "smoke_peak_rss_bytes": max(smoke_a["peak_rss_bytes"], smoke_b["peak_rss_bytes"]),
                  "estimated_checkpoint_bytes_per_arm": config["checkpoint_disk_estimate_bytes_per_arm"],
                  "free_disk_bytes": shutil.disk_usage(run_dir).free,
                  "hard_cap_seconds_per_arm": config["max_seconds_per_arm"]}
        write_json(run_dir / "budget_before_training.json", budget)
        if max(estimated.values()) >= 900 or budget["smoke_peak_rss_bytes"] > config["max_peak_ram_bytes"]:
            raise RuntimeError("Measured pilot exceeds the unapproved 15-minute or RAM threshold")
        state("TRAINING")
        training = {}
        for label, weight in (("a", 0.), ("b", .5)):
            training[label] = train(**common, run_dir=run_dir / f"arm_{label}", plan=schedule,
                                    steps=int(config["steps_per_arm"]), contrast_weight=weight)
        if any(item["status"] != "complete" for item in training.values()):
            raise RuntimeError("Incomplete candidate run")
        for key in ("task_tokens", "prose_tokens", "supervised_answer_tokens", "complete_pairs", "plan_sha256"):
            if training["a"][key] != training["b"][key]:
                raise ValueError(f"Candidate supervision or prose schedule differs: {key}")
        state("VALIDATION")
        free, ranked = {}, {}
        for label, item in training.items():
            checkpoint = Path(item["checkpoint"])
            free[label] = evaluate_free(checkpoint, foundation, data_dir,
                                        run_dir / f"arm_{label}_free.json",
                                        splits=("validation", "test_id", "test_combinations",
                                                "test_names", "test_templates", "test_distractors"))
            ranked[label] = evaluate_ranking(checkpoint, foundation, data_dir,
                                              run_dir / f"arm_{label}_ranking.json",
                                              splits=("validation", "test_id", "test_combinations",
                                                      "test_names", "test_templates", "test_distractors"))
        state("REGRESSIONS")
        suites = regressions(run_dir)
        integrity = (verify(data_dir)["pair_manifest_sha256"] == audit["pair_manifest_sha256"] and
                     sha256(source) == source_hash and
                     all(sha256(Path(item["checkpoint"])) == item["checkpoint_sha256"]
                         for item in training.values()))
        selection = select(baseline, free, ranked, training, gates, integrity=integrity,
                           regressions=all(item["exit_code"] == 0 for item in suites.values()))
        write_json(run_dir / "selection.json", selection)
        confirmation = None
        decision = "rejected"
        if selection["selected"]:
            state("CONFIRMATION")
            checkpoint = Path(training[selection["selected"]]["checkpoint"])
            final_free = evaluate_free(checkpoint, foundation, data_dir,
                                       run_dir / "selected_confirmation_free.json", splits=("confirmation",))
            final_rank = evaluate_ranking(checkpoint, foundation, data_dir,
                                           run_dir / "selected_confirmation_ranking.json", splits=("confirmation",))
            confirmation = confirm(final_free, final_rank, gates)
            decision = confirmation["decision"]
            write_json(run_dir / "confirmation_decision.json", confirmation)
        write_json(run_dir / "decision.json", {"decision": decision, "selection": selection,
                                                "confirmation_opened": confirmation is not None})
        state("REGISTRY")
        registry = ModelRegistry(ROOT / "registry" / "models.json")
        for label, item in training.items():
            key = f"{identifier}-{label}"
            registry.register(key, Path(item["checkpoint"]), "candidate",
                              parent="v03-5m-foundation", evidence=str(run_dir / "decision.json"))
            registry.transition(key, decision if selection["selected"] == label else "rejected",
                                str(run_dir / "decision.json"))
        state(decision.upper())
        result = {"id": identifier, "dataset": audit, "budget": budget,
                  "baseline": {"free": baseline["summary"], "ranking": baseline_rank["summary"],
                               "prose": baseline["prose"]},
                  "arms": {label: {"training": training[label], "free": free[label]["summary"],
                                   "ranking": ranked[label]["summary"], "prose": free[label]["prose"],
                                   "samples": free[label]["samples"],
                                   "inference_tokens_per_second_median":
                                   free[label]["inference_tokens_per_second_median"]}
                           for label in ("a", "b")},
                  "selection": selection, "confirmation": confirmation, "decision": decision,
                  "regressions": suites}
        write_json(run_dir / "result.json", result)
        return result
    except BaseException as error:
        state("CANCELLED" if isinstance(error, KeyboardInterrupt) else "FAILED")
        write_json(run_dir / "error.json", {"type": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    result = run()
    print(json.dumps({"id": result["id"], "decision": result["decision"],
                      "selected": result["selection"]["selected"]}, indent=2))
