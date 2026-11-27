"""One explicit v0.7 experiment; sealed confirmation opens only after eligibility."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from .common import ROOT, read_yaml, sha256, utc_now, write_json
from .dataset_verifier import read_split
from .model_registry import ModelRegistry
from .student_adapter import validate_checkpoint
from .v06_run import regressions
from .v06_train import train
from .v07_data import build, verify
from .v07_eval import evaluate
from .v07_selection import confirm, select
from .v07_teacher import collect
from .v07_train import sampling_plan

CONFIG = ROOT / "configs" / "v07_experiment.yaml"
GATES = ROOT / "configs" / "v07_promotion.yaml"


def run() -> dict:
    config, gates = read_yaml(CONFIG), read_yaml(GATES)
    identifier = config["id"]
    if not identifier.startswith("v07-") or any(character in identifier for character in "\\/:"):
        raise ValueError("Invalid versioned identifier")
    run_dir = ROOT / "experiments" / identifier
    data_dir = ROOT / "datasets" / "generated" / identifier
    if run_dir.exists() or data_dir.exists():
        raise FileExistsError("Versioned v0.7 run already exists")
    if int(config["steps_per_arm"]) > 1000 or float(config["max_seconds_per_arm"]) >= 900:
        raise ValueError("Unapproved training budget")
    if int(config["cpu_threads"]) != 8 or int(config["batch_size"]) != 16:
        raise ValueError("Unreviewed CPU configuration")
    if [int(config["arms"][arm]["prose_examples"]) for arm in ("a", "b", "c")] != [0, 4, 2]:
        raise ValueError("The three predeclared arms changed")
    run_dir.mkdir(parents=True)
    history = []
    def state(value: str) -> None:
        history.append({"state": value, "at": utc_now()})
        write_json(run_dir / "state.json", {"state": value, "history": history,
                   "config_sha256": sha256(CONFIG), "gate_sha256": sha256(GATES)}, replace=True)
    source = (ROOT / config["source_checkpoint"]).resolve()
    foundation = (ROOT / config["foundation_manifest"]).resolve()
    try:
        state("PREPARING_DATA")
        source_hash = sha256(source)
        validate_checkpoint(source, foundation)
        for name in ("previous_a", "previous_b"):
            validate_checkpoint((ROOT / config[name]).resolve(), foundation)
        dataset_manifest = build(data_dir, train_groups=int(config["train_groups"]),
                                 validation_groups=int(config["validation_groups"]),
                                 test_groups=int(config["test_groups"]),
                                 train_seed=int(config["train_seed"]),
                                 evaluation_seed=int(config["evaluation_seed"]))
        audit = verify(data_dir)
        write_json(run_dir / "dataset_audit.json", audit)
        write_json(run_dir / "frozen_before_training.json", {
            "created_utc": utc_now(), "dataset_manifest_sha256": audit["manifest_sha256"],
            "split_sha256": {key: value["sha256"] for key, value in audit["splits"].items()},
            "gates_sha256": sha256(GATES), "config_sha256": sha256(CONFIG),
            "confirmation_sealed": True})
        state("DIAGNOSING")
        baseline = evaluate(source, foundation, data_dir, run_dir / "baseline_validation.json",
                            splits=("validation",), diagnostics=True)
        previous = {}
        for label in ("a", "b"):
            previous[label] = evaluate((ROOT / config[f"previous_{label}"]).resolve(), foundation,
                                       data_dir, run_dir / f"v06_{label}_validation.json",
                                       splits=("validation",), diagnostics=label == "a")
        state("TEACHER_DATA")
        accepted, rejected = collect(data_dir, run_dir, int(config["teacher_requests"]))
        rows = read_split(data_dir, "train") + accepted
        plan, stages = sampling_plan(rows, int(config["steps_per_arm"]), int(config["train_seed"]))
        write_json(run_dir / "curriculum.json", {"stages": stages, "teacher_rows": len(accepted),
                                                    "plans_sha256": sha256(data_dir / "manifest.json")})
        state("SMOKE_AND_BUDGET")
        smoke_plan, _ = sampling_plan(rows, 5, int(config["train_seed"]))
        smoke = train(source=source, foundation=foundation, dataset=data_dir,
                      run_dir=run_dir / "smoke", arm="task_only", steps=5,
                      seed=int(config["train_seed"]), max_seconds=120,
                      teacher_rows=accepted, sampling_plan=smoke_plan, identity_version="v07")
        if smoke["status"] != "complete":
            raise RuntimeError("Training smoke failed")
        estimated_seconds = smoke["duration_seconds"] / 5 * int(config["steps_per_arm"]) * 2
        budget = {"smoke_seconds": smoke["duration_seconds"], "steps_per_arm": config["steps_per_arm"],
                  "estimated_seconds_per_arm_conservative": estimated_seconds,
                  "estimated_all_arms_seconds": estimated_seconds * 3,
                  "smoke_peak_rss_bytes": smoke["peak_rss_bytes"],
                  "estimated_checkpoint_bytes_per_arm": config["checkpoint_disk_estimate_bytes_per_arm"],
                  "free_disk_bytes": shutil.disk_usage(run_dir).free,
                  "hard_cap_seconds_per_arm": config["max_seconds_per_arm"]}
        write_json(run_dir / "budget_before_training.json", budget)
        if estimated_seconds >= 900 or budget["smoke_peak_rss_bytes"] > config["max_peak_ram_bytes"]:
            raise RuntimeError("Pilot predicts an unapproved time or memory budget")
        state("TRAINING")
        common = {"source": source, "foundation": foundation, "dataset": data_dir,
                  "steps": int(config["steps_per_arm"]), "seed": int(config["train_seed"]),
                  "batch_size": 16, "lr": float(config["learning_rate"]),
                  "max_seconds": float(config["max_seconds_per_arm"]), "teacher_rows": accepted,
                  "sampling_plan": plan, "identity_version": "v07"}
        training = {}
        for label in ("a", "b", "c"):
            prose_examples = int(config["arms"][label]["prose_examples"])
            training[label] = train(**common, run_dir=run_dir / f"arm_{label}",
                                    arm="task_only" if not prose_examples else "task_prose",
                                    prose_examples=prose_examples)
        if any(value["status"] != "complete" for value in training.values()):
            raise RuntimeError("At least one arm did not finish its bounded budget")
        if len({value["processed_tokens"] for value in training.values()}) != 1 or \
                len({value["plan_sha256"] for value in training.values()}) != 1:
            raise ValueError("Arms did not match processed tokens and data order")
        state("EVALUATING_VALIDATION")
        candidates = {}
        for label, item in training.items():
            candidates[label] = evaluate(Path(item["checkpoint"]), foundation, data_dir,
                                         run_dir / f"arm_{label}_validation_tests.json",
                                         splits=("validation", "test_id", "test_combinations",
                                                 "test_names", "test_templates", "test_distractors"))
        state("REGRESSION_TESTS")
        suites = regressions(run_dir)
        regression_ok = all(value["exit_code"] == 0 for value in suites.values())
        integrity = (verify(data_dir)["manifest_sha256"] == audit["manifest_sha256"] and
                     sha256(source) == source_hash and
                     all(sha256(Path(value["checkpoint"])) == value["checkpoint_sha256"]
                         for value in training.values()))
        selection = select(baseline, candidates, training, gates,
                           integrity=integrity, regressions=regression_ok)
        write_json(run_dir / "selection.json", selection)
        final = None
        decision = "rejected"
        if selection["selected"]:
            state("CONFIRMATION")
            label = selection["selected"]
            final = evaluate(Path(training[label]["checkpoint"]), foundation, data_dir,
                             run_dir / "selected_confirmation.json", splits=("confirmation",))
            decision = confirm(final, gates)["decision"]
            write_json(run_dir / "confirmation_decision.json", confirm(final, gates))
        state("REGISTRY")
        write_json(run_dir / "decision.json", {"decision": decision, "selection": selection,
                                                "confirmation_opened": final is not None})
        registry = ModelRegistry(ROOT / "registry" / "models.json")
        for label, item in training.items():
            key = f"{identifier}-{label}"
            registry.register(key, Path(item["checkpoint"]), "candidate",
                              parent="v03-5m-foundation", evidence=str(run_dir / "decision.json"))
            registry.transition(key, decision if label == selection["selected"] else "rejected",
                                str(run_dir / "decision.json"))
        state(decision.upper())
        result = {"id": identifier, "dataset": audit, "teacher_requests": len(accepted) + len(rejected),
                  "teacher_accepted": len(accepted), "teacher_rejected": len(rejected),
                  "budget": budget, "baseline": {"summary": baseline["summary"], "prose": baseline["prose"]},
                  "previous": {label: {"summary": item["summary"], "prose": item["prose"]}
                               for label, item in previous.items()},
                  "arms": {label: {"training": training[label], "summary": candidates[label]["summary"],
                                   "prose": candidates[label]["prose"],
                                   "inference_tokens_per_second_median":
                                   candidates[label]["inference_tokens_per_second_median"]}
                           for label in training},
                  "selection": selection,
                  "confirmation": {"summary": final["summary"], "prose": final["prose"]} if final else None,
                  "decision": decision, "regressions": suites}
        write_json(run_dir / "result.json", result)
        return result
    except BaseException as error:
        state("CANCELLED" if isinstance(error, KeyboardInterrupt) else "FAILED")
        write_json(run_dir / "error.json", {"type": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    value = run()
    print(json.dumps({"id": value["id"], "decision": value["decision"],
                      "selected": value["selection"]["selected"]}, indent=2))
