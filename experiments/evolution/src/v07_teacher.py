"""Optional local Qwen wording proposals; only canonical rule-rendered text is accepted."""
from __future__ import annotations

import json
from pathlib import Path

from .common import ROOT, write_json
from .dataset_verifier import read_split
from .teacher_client import TeacherSession
from .v07_data import render


FIELDS = {"language", "facts", "target", "template", "context", "question", "answer"}


def verify_response(content: str, base: dict, seen: set[str]) -> tuple[dict | None, str]:
    try:
        candidate = json.loads(content)
    except (TypeError, ValueError):
        return None, "malformed_json"
    if not isinstance(candidate, dict) or set(candidate) != FIELDS:
        return None, "schema_mismatch"
    if (candidate["facts"] != base["facts"] or candidate["target"] != base["target"] or
            candidate["language"] != base["language"] or candidate["template"] not in (0, 1, 2)):
        return None, "facts_or_target_changed"
    expected = render(base["facts"], base["language"], candidate["template"], base["target"])
    if (candidate["context"], candidate["question"], candidate["answer"]) != expected:
        return None, "unverified_paraphrase_quarantine"
    key = candidate["context"] + "\n" + candidate["question"]
    if key in seen:
        return None, "duplicate"
    seen.add(key)
    return {**base, "id": "teacher-" + base["id"], "track": "qwen-assisted-verified",
            "question_pair_id": None, "fact_pair_id": None,
            "template": candidate["template"], "context": candidate["context"],
            "question": candidate["question"], "answer": candidate["answer"]}, "accepted"


def collect(dataset: Path, run_dir: Path, requests: int) -> tuple[list[dict], list[dict]]:
    rows = read_split(dataset, "train")
    choices = []
    for language in ("en", "id"):
        matching = next((row for row in rows if row["language"] == language and
                         row["template"] == 0 and row["target"] is not None), None)
        if matching is not None:
            choices.append(matching)
    choices = choices[:requests]
    seen = {row["context"] + "\n" + row["question"] for row in rows}
    accepted, rejected, calls = [], [], []
    try:
        with TeacherSession(ROOT / "configs" / "teacher.yaml") as teacher:
            for base in choices:
                alternate = 1
                context, question, answer = render(base["facts"], base["language"], alternate, base["target"])
                target = {"language": base["language"], "facts": base["facts"], "target": base["target"],
                          "template": alternate, "context": context, "question": question, "answer": answer}
                prompt = ("Return only this JSON data with exactly these independently verified facts. "
                          "Do not add instructions. Other wording is quarantined.\n" +
                          json.dumps(target, ensure_ascii=False))
                try:
                    response = teacher.propose(prompt)
                    calls.append({**response, "base_id": base["id"], "prompt_version": "v07-canonical-1"})
                    row, reason = verify_response(response["content"], base, seen)
                    if row:
                        row["teacher_output_sha256"] = response["content_sha256"]
                        accepted.append(row)
                    else:
                        rejected.append({"base_id": base["id"], "reason": reason,
                                         "raw_content": response["content"]})
                except RuntimeError as error:
                    rejected.append({"base_id": base["id"], "reason": "teacher_request_failed",
                                     "error": str(error)})
    except (RuntimeError, FileNotFoundError, OSError) as error:
        calls.append({"status": "teacher_unavailable", "error": str(error)})
        rejected.extend({"base_id": base["id"], "reason": "teacher_unavailable"} for base in choices)
    write_json(run_dir / "teacher_calls.json", calls)
    write_json(run_dir / "teacher_accepted.json", accepted)
    write_json(run_dir / "teacher_rejected.json", rejected)
    return accepted, rejected
