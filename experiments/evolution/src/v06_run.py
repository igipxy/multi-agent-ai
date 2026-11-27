"""One explicit, bounded v0.6 two-arm experiment; never runs as a scheduler."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .common import LAB, ROOT, TINY, read_yaml, sha256, utc_now, write_json
from .model_registry import ModelRegistry
from .student_adapter import validate_checkpoint
from .v06_data import EVALUATION, build, verify
from .v06_eval import evaluate
from .v06_teacher import collect
from .v06_train import train

CONFIG = ROOT / "configs" / "v06_experiment.yaml"
GATES = ROOT / "configs" / "v06_promotion.yaml"


def decision(baseline: dict, candidate: dict, confirmation: dict, training: dict,
             gates: dict, *, integrity: bool, regressions: bool) -> dict:
    val = candidate["summary"]["validation"]
    answerable = candidate["summary"]["validation_answerable"]
    pair = candidate["summary"]["validation_pairs"]
    final = confirmation["summary"]["confirmation"]
    final_pair = confirmation["summary"]["confirmation_pairs"]
    base = baseline["summary"]["validation"]
    checks = {
        "validation_accuracy": val["accuracy"] >= gates["minimum_validation_accuracy"],
        "validation_answerable": answerable["accuracy"] >= gates["minimum_validation_answerable_accuracy"],
        "validation_pair": pair["paired_accuracy"] >= gates["minimum_validation_paired_accuracy"],
        "above_unknown": val["accuracy"] - val["references"]["always_unknown"] / val["n"] >= gates["minimum_over_always_unknown"],
        "above_last_color": val["accuracy"] - val["references"]["last_attribute"] / val["n"] >= gates["minimum_over_last_attribute"],
        "not_unknown_prior": answerable["unknown_predictions"] / answerable["n"] <= gates["maximum_answerable_unknown_fraction"],
        "confirmation_accuracy": final["accuracy"] >= gates["minimum_confirmation_accuracy"],
        "confirmation_pair": final_pair["paired_accuracy"] >= gates["minimum_confirmation_paired_accuracy"],
        "validation_improved": val["accuracy"] > base["accuracy"],
        "english_prose": candidate["prose"]["en"]["loss"] - baseline["prose"]["en"]["loss"] <= gates["maximum_en_prose_loss_increase"],
        "indonesian_prose": candidate["prose"]["id"]["loss"] - baseline["prose"]["id"]["loss"] <= gates["maximum_id_prose_loss_increase"],
        "integrity": integrity,
        "resource_limit": training["status"] == "complete" and training["peak_rss_bytes"] <= gates["maximum_peak_ram_bytes"],
        "regressions": regressions,
    }
    return {"decision": "promoted" if all(checks.values()) else "rejected", "checks": checks,
            "thresholds": gates}


def regressions(run_dir: Path) -> dict:
    desktop_python = LAB.parents[1] / "work" / "desktop-venv314" / "Scripts" / "python.exe"
    suites = [("evolution", sys.executable, ["-m", "pytest", "tests", "-q"], ROOT),
              ("tinylm", sys.executable, ["-m", "pytest", "tests", "-q"], TINY),
              ("desktop", str(desktop_python), ["-m", "unittest", "discover", "-s", "desktop", "-q"], LAB)]
    output = {}
    for name, executable, args, cwd in suites:
        try:
            result = subprocess.run([str(executable), *args], cwd=cwd, capture_output=True,
                                    text=True, timeout=180, check=False)
            output[name] = {"exit_code": result.returncode,
                            "output": (result.stdout + result.stderr)[-12000:]}
        except (OSError, subprocess.TimeoutExpired) as error:
            output[name] = {"exit_code": -1, "output": str(error)}
    write_json(run_dir / "regressions.json", output)
    return output


def run() -> dict:
    config, gates = read_yaml(CONFIG), read_yaml(GATES)
    identifier = config["id"]
    if not identifier.startswith("v06-") or any(ch in identifier for ch in "\\/:"):
        raise ValueError("Invalid versioned experiment ID")
    run_dir = ROOT / "experiments" / identifier
    data_dir = ROOT / "datasets" / "generated" / identifier
    if run_dir.exists() or data_dir.exists():
        raise FileExistsError("Versioned v0.6 experiment already exists")
    run_dir.mkdir(parents=True)
    state_path = run_dir / "state.json"
    hashes = {"experiment": sha256(CONFIG), "promotion": sha256(GATES)}
    history = []
    def state(value: str) -> None:
        history.append({"state": value, "at": utc_now()})
        write_json(state_path, {"state": value, "history": history, "config_hashes": hashes}, replace=True)
    source = (ROOT / config["source_checkpoint"]).resolve()
    old = (ROOT / config["previous_candidate"]).resolve()
    foundation = (ROOT / config["foundation_manifest"]).resolve()
    try:
        state("PREPARING")
        validate_checkpoint(source, foundation)
        validate_checkpoint(old, foundation)
        if int(config["steps_per_arm"]) > 1000 or float(config["max_seconds_per_arm"]) >= 900:
            raise ValueError("Run exceeds approved step/time bounds")
        if int(config["cpu_threads"]) != 8 or int(config["batch_size"]) != 16:
            raise ValueError("Only reviewed CPU configuration is supported")
        if float(config["mix_prose_example_fraction"]) != 0.25:
            raise ValueError("Prose mix differs from predeclared reviewed variant")
        build(data_dir, train_rows=int(config["train_rows"]),
              evaluation_rows=int(config["evaluation_rows_per_split"]),
              train_seed=int(config["train_seed"]), evaluation_seed=int(config["evaluation_seed"]))
        dataset_audit = verify(data_dir)
        write_json(run_dir / "dataset_audit.json", dataset_audit)
        state("BASELINE_DIAGNOSTIC")
        base = evaluate(source, foundation, data_dir, run_dir / "baseline_validation.json",
                        splits=("validation",), diagnostics=True)
        previous = evaluate(old, foundation, data_dir, run_dir / "v05_candidate_validation.json",
                            splits=("validation",), diagnostics=True)
        state("TEACHER_DATA")
        accepted, rejected = collect(data_dir, run_dir, int(config["teacher_requests"]))
        state("SMOKE")
        smoke = train(source=source, foundation=foundation, dataset=data_dir,
                      run_dir=run_dir / "smoke_task_only", arm="task_only", steps=5,
                      seed=int(config["train_seed"]), max_seconds=120, teacher_rows=accepted)
        if smoke["status"] != "complete":
            raise RuntimeError("Training smoke did not complete")
        state("TRAINING_A")
        common = {"source": source, "foundation": foundation, "dataset": data_dir,
                  "steps": int(config["steps_per_arm"]), "seed": int(config["train_seed"]),
                  "batch_size": int(config["batch_size"]), "lr": float(config["learning_rate"]),
                  "max_seconds": float(config["max_seconds_per_arm"]), "teacher_rows": accepted}
        arm_a = train(**common, run_dir=run_dir / "arm_a_task_only", arm="task_only")
        state("TRAINING_B")
        arm_b = train(**common, run_dir=run_dir / "arm_b_task_prose", arm="task_prose")
        if arm_a["status"] != "complete" or arm_b["status"] != "complete":
            raise RuntimeError("An arm stopped before its precommitted step budget")
        if arm_a["processed_tokens"] != arm_b["processed_tokens"] or arm_a["plan_sha256"] != arm_b["plan_sha256"]:
            raise ValueError("Arms have mismatched processed tokens or task sampling plans")
        state("VALIDATION_SELECTION")
        eval_a = evaluate(Path(arm_a["checkpoint"]), foundation, data_dir,
                          run_dir / "arm_a_validation_and_tests.json", splits=EVALUATION[:-1])
        eval_b = evaluate(Path(arm_b["checkpoint"]), foundation, data_dir,
                          run_dir / "arm_b_validation_and_tests.json", splits=EVALUATION[:-1])
        score = lambda value: (value["summary"]["validation_pairs"]["paired_accuracy"],
                               value["summary"]["validation_answerable"]["accuracy"],
                               value["summary"]["validation"]["accuracy"])
        selected = "a" if score(eval_a) >= score(eval_b) else "b"
        write_json(run_dir / "selection.json", {"selected": selected, "rule": "validation paired, answerable, overall; ties favor A",
                                                 "a": score(eval_a), "b": score(eval_b)})
        state("CONFIRMATION")
        chosen_eval, chosen_train = (eval_a, arm_a) if selected == "a" else (eval_b, arm_b)
        final = evaluate(Path(chosen_train["checkpoint"]), foundation, data_dir,
                         run_dir / "selected_confirmation.json", splits=("confirmation",))
        test_results = regressions(run_dir)
        integrity = (dataset_audit["manifest_sha256"] == sha256(data_dir / "manifest.json") and
                     all(value["checkpoint_sha256"] == sha256(Path(value["checkpoint"])) for value in (arm_a, arm_b)) and
                     source != Path(arm_a["checkpoint"]) != Path(arm_b["checkpoint"]))
        verdict = decision(base, chosen_eval, final, chosen_train, gates, integrity=integrity,
                           regressions=all(value["exit_code"] == 0 for value in test_results.values()))
        write_json(run_dir / "decision.json", verdict)
        registry = ModelRegistry(ROOT / "registry" / "models.json")
        for label, training in (("a", arm_a), ("b", arm_b)):
            key = f"{identifier}-{label}"
            registry.register(key, Path(training["checkpoint"]), "candidate", parent="v03-5m-foundation",
                              evidence=str(run_dir / "decision.json"))
            registry.transition(key, verdict["decision"] if label == selected else "rejected",
                                str(run_dir / "decision.json"))
        state(verdict["decision"].upper())
        result = {"id": identifier, "selected": selected, "teacher_accepted": len(accepted),
                  "teacher_rejected": len(rejected), "dataset": dataset_audit,
                  "baseline": {"summary": base["summary"], "prose": base["prose"]},
                  "previous": {"summary": previous["summary"], "prose": previous["prose"]},
                  "arm_a": {"training": arm_a, "summary": eval_a["summary"], "prose": eval_a["prose"]},
                  "arm_b": {"training": arm_b, "summary": eval_b["summary"], "prose": eval_b["prose"]},
                  "confirmation": {"summary": final["summary"], "prose": final["prose"]},
                  "decision": verdict, "regressions": test_results}
        write_json(run_dir / "result.json", result)
        return result
    except BaseException as error:
        state("FAILED" if not isinstance(error, KeyboardInterrupt) else "CANCELLED")
        write_json(run_dir / "error.json", {"type": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    result = run()
    print(json.dumps({"id": result["id"], "selected": result["selected"],
                      "decision": result["decision"]["decision"]}, indent=2))
