"""One bounded, persisted research cycle; terminal states are never replayed."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from .common import LAB, ROOT, TINY, read_yaml, sha256, utc_now, write_json
from .dataset_generator import build
from .dataset_registry import record
from .dataset_verifier import read_split, teacher_prompt, verify_splits, verify_teacher
from .evaluator import evaluate
from .model_registry import ModelRegistry
from .promotion import decide
from .student_adapter import train, validate_checkpoint
from .teacher_client import TeacherSession

STATES = ("IDLE", "PREPARING_DATA", "VERIFYING_DATA", "READY_TO_TRAIN", "TRAINING",
          "EVALUATING", "AWAITING_APPROVAL", "PROMOTED", "REJECTED", "FAILED", "CANCELLED")


class Controller:
    def __init__(self, config_dir: Path = ROOT / "configs"):
        self.config_dir = config_dir
        self.experiment = read_yaml(config_dir / "experiment.yaml")
        self.student = read_yaml(config_dir / "student.yaml")
        self.teacher = read_yaml(config_dir / "teacher.yaml")
        self.promotion = read_yaml(config_dir / "promotion.yaml")
        self.identifier = self.experiment["id"]
        if not isinstance(self.identifier, str) or not self.identifier.startswith("evolution-"):
            raise ValueError("Experiment ID must be a fixed evolution-* directory name")
        self.run_dir = ROOT / "experiments" / self.identifier
        self.data_dir = ROOT / "datasets" / "generated" / self.identifier
        self.state_path = self.run_dir / "state.json"
        self.config_hashes = {name: sha256(config_dir / f"{name}.yaml") for name in
                              ("experiment", "student", "teacher", "promotion")}
        self.baseline = (ROOT / self.student["baseline_checkpoint"]).resolve()
        self.foundation = (ROOT / self.student["foundation_manifest"]).resolve()

    def state(self, status: str, **detail) -> None:
        if status not in STATES:
            raise ValueError(status)
        previous = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else None
        history = (previous or {}).get("history", []) + [{"status": status, "at": utc_now()}]
        value = {"experiment_id": self.identifier, "status": status, "history": history,
                 "config_hashes": self.config_hashes,
                 "data_manifest_sha256": sha256(self.data_dir / "manifest.json")
                     if (self.data_dir / "manifest.json").exists() else None,
                 "detail": detail}
        write_json(self.state_path, value, replace=True)

    def _prepare_teacher(self) -> tuple[list[dict], list[dict], list[dict]]:
        train_rows = read_split(self.data_dir, "train")
        keys = {r["context"] + "\n" + r["question"] for r in train_rows}
        from .common import text_hash
        used = {text_hash(key) for key in keys}
        accepted, rejected, calls = [], [], []
        count = min(int(self.teacher["requests"]), int(self.experiment["teacher_examples"]))
        selected = [train_rows[i * len(train_rows) // count] for i in range(count)]
        try:
            with TeacherSession(self.config_dir / "teacher.yaml") as teacher:
                for base in selected:
                    prompt = teacher_prompt(base)
                    try:
                        response = teacher.propose(prompt)
                        calls.append({key: value for key, value in response.items() if key != "content"})
                        row, reason = verify_teacher(response["content"], base, used)
                        if row is None:
                            rejected.append({"base_id": base["id"], "reason": reason,
                                             "raw_content": response["content"],
                                             "content_sha256": response["content_sha256"]})
                        else:
                            row["teacher_output_sha256"] = response["content_sha256"]
                            accepted.append(row)
                    except RuntimeError as error:
                        rejected.append({"base_id": base["id"], "reason": "teacher_request_failed",
                                         "error": str(error)})
        except (RuntimeError, FileNotFoundError, OSError) as error:
            calls.append({"error": str(error), "status": "teacher_unavailable"})
            for base in selected:
                rejected.append({"base_id": base["id"], "reason": "teacher_unavailable"})
        write_json(self.run_dir / "teacher_accepted.json", accepted)
        write_json(self.run_dir / "teacher_rejected.json", rejected)
        write_json(self.run_dir / "teacher_requests.json", calls)
        return accepted, rejected, calls

    def _regressions(self) -> dict:
        desktop_python = LAB.parents[1] / "work" / "desktop-venv314" / "Scripts" / "python.exe"
        cases = [("tinylm", sys.executable, ["-m", "pytest", "tests", "-q"], TINY),
                 ("desktop", str(desktop_python), ["-m", "unittest", "discover", "-s", "desktop", "-q"], LAB)]
        result = {}
        for name, executable, args, cwd in cases:
            try:
                completed = subprocess.run([str(executable), *args], cwd=cwd,
                                           capture_output=True, text=True, timeout=150, check=False)
                result[name] = {"exit_code": completed.returncode,
                                "output": (completed.stdout + completed.stderr)[-12000:]}
            except (OSError, subprocess.TimeoutExpired) as error:
                result[name] = {"exit_code": -1, "output": str(error)}
        write_json(self.run_dir / "regressions.json", result)
        return result

    def run(self, *, resume: bool = False) -> dict:
        if self.run_dir.exists() and not resume:
            raise FileExistsError(f"Cycle already exists; never repeat it automatically: {self.run_dir}")
        if resume:
            if not self.state_path.exists():
                raise ValueError("No interrupted cycle exists to resume")
            prior = json.loads(self.state_path.read_text(encoding="utf-8"))
            if prior["status"] in {"PROMOTED", "REJECTED", "FAILED", "CANCELLED"}:
                raise ValueError("A terminal cycle cannot be replayed")
            if prior["config_hashes"] != self.config_hashes:
                raise ValueError("Config hashes changed since interruption")
            if prior["data_manifest_sha256"] and prior["data_manifest_sha256"] != sha256(self.data_dir / "manifest.json"):
                raise ValueError("Dataset hash changed since interruption")
            if prior["status"] not in {"READY_TO_TRAIN", "TRAINING"}:
                raise ValueError("Resume is supported only at the bounded training stage")
        else:
            self.run_dir.mkdir(parents=True)
            self.state("IDLE")
        try:
            validate_checkpoint(self.baseline, self.foundation)
            registry = ModelRegistry(ROOT / "registry" / "models.json")
            if "v03-5m-foundation" not in registry.data["models"]:
                registry.register("v03-5m-foundation", self.baseline, "baseline")
            if not resume:
                self.state("PREPARING_DATA")
                build(self.data_dir, train_count=int(self.experiment["train_examples"]),
                      validation_count=int(self.experiment["validation_examples"]),
                      test_count=int(self.experiment["test_examples_per_split"]),
                      train_seed=int(self.experiment["data_seed"]),
                      evaluation_seed=int(self.experiment["evaluation_seed"]))
                self.state("VERIFYING_DATA")
                verification = verify_splits(self.data_dir)
                write_json(self.run_dir / "verification.json", verification)
                accepted, rejected, calls = self._prepare_teacher()
                record(self.data_dir, accepted, rejected, calls,
                       ROOT / "datasets" / "manifests" / f"{self.identifier}.json")
                baseline_eval = evaluate(self.baseline, self.foundation, self.data_dir,
                                         self.run_dir / "baseline_evaluation.json")
                self.state("READY_TO_TRAIN")
            else:
                accepted = json.loads((self.run_dir / "teacher_accepted.json").read_text(encoding="utf-8"))
                baseline_eval = json.loads((self.run_dir / "baseline_evaluation.json").read_text(encoding="utf-8"))
                verification = verify_splits(self.data_dir)
            started = time.perf_counter()
            self.state("TRAINING")
            run_dir = self.run_dir / "training"
            resume_checkpoint = None
            if resume and (run_dir / "latest.json").exists():
                latest = json.loads((run_dir / "latest.json").read_text(encoding="utf-8"))
                resume_checkpoint = run_dir / latest["checkpoint"]
            training = train(baseline=self.baseline, foundation_manifest=self.foundation,
                             dataset_dir=self.data_dir, teacher_rows=accepted,
                             run_dir=run_dir, settings=self.student, resume=resume_checkpoint)
            if training["status"] != "complete":
                self.state("CANCELLED" if training["status"] == "cancelled" else "FAILED",
                           reason=training["status"])
                return {"training": training, "status": training["status"]}
            if time.perf_counter() - started > int(self.experiment["max_total_seconds"]):
                raise TimeoutError("Cycle elapsed time exceeded its fixed bound")
            self.state("EVALUATING")
            candidate_checkpoint = Path(training["checkpoint"])
            candidate_eval = evaluate(candidate_checkpoint, self.foundation, self.data_dir,
                                      self.run_dir / "candidate_evaluation.json")
            regressions = self._regressions()
            regressions_passed = all(row["exit_code"] == 0 for row in regressions.values())
            integrity = verification["manifest_sha256"] == sha256(self.data_dir / "manifest.json")
            integrity = integrity and training["checkpoint_sha256"] == sha256(candidate_checkpoint)
            self.state("AWAITING_APPROVAL", note="Research-registry decision pending fixed gate calculation; desktop never changes")
            decision = decide(baseline_eval, candidate_eval, self.promotion,
                              integrity=integrity, training=training,
                              regressions_passed=regressions_passed)
            write_json(self.run_dir / "decision.json", decision)
            registry.register(self.identifier, candidate_checkpoint, "candidate",
                              parent="v03-5m-foundation", evidence=str(self.run_dir / "decision.json"))
            registry.transition(self.identifier, decision["decision"], str(self.run_dir / "decision.json"))
            self.state(decision["decision"].upper(), failed_checks=[k for k, v in decision["checks"].items() if not v])
            result = {"experiment_id": self.identifier, "teacher_requests": len(json.loads((self.run_dir / "teacher_requests.json").read_text(encoding="utf-8"))),
                      "accepted": len(accepted), "rejected": len(json.loads((self.run_dir / "teacher_rejected.json").read_text(encoding="utf-8"))),
                      "dataset": verification, "training": training,
                      "baseline": {"summary": baseline_eval["summary"], "prose": baseline_eval["prose"]},
                      "candidate": {"summary": candidate_eval["summary"], "prose": candidate_eval["prose"]},
                      "decision": decision, "regressions": regressions}
            write_json(self.run_dir / "result.json", result)
            return result
        except KeyboardInterrupt:
            self.state("CANCELLED")
            raise
        except BaseException as error:
            self.state("FAILED", error=str(error))
            raise
