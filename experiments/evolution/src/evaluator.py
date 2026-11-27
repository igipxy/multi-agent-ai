"""Independent, frozen exact-answer evaluation and prose-loss audit."""
from __future__ import annotations

import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import torch

from .common import LAB, write_json
from .dataset_generator import COLORS, NAMES, PET_NAMES, UNSEEN_NAMES
from .dataset_verifier import read_split

sys.path.insert(0, str(LAB / "experiments"))
from tinylm.src.data import evaluate_loss, open_tokens  # noqa: E402
from tinylm.src.generate import generate_text, load_trained  # noqa: E402

SPLITS = ("validation", "test_id", "test_combinations", "test_templates", "test_names")


def normalize(text: str) -> str:
    first = (text.split("<|endofdoc|>", 1)[0].splitlines() or [""])[0].strip().casefold()
    return re.sub(r"[^\w ]", "", " ".join(first.split()))


def wilson(correct: int, total: int) -> tuple[float, float]:
    if total < 1:
        raise ValueError("Confidence interval requires nonempty set")
    z = 1.96
    p = correct / total
    center = (p + z*z/(2*total)) / (1 + z*z/total)
    radius = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / (1 + z*z/total)
    return max(0.0, center-radius), min(1.0, center+radius)


def heuristic(row: dict) -> str:
    text = row["context"].casefold()
    lang = 0 if row["language"] == "en" else 1
    task = row["task"]
    if task == "missing":
        return "unknown" if lang == 0 else "tidak diketahui"
    if task == "attribute":
        candidates = [word[lang] for word in COLORS]
        return max(candidates, key=lambda word: text.rfind(word))
    if task == "recall":
        candidates = [name for name in PET_NAMES if name.casefold() in text]
        return candidates[0] if candidates else ""
    candidates = [name for name in NAMES + UNSEEN_NAMES if name.casefold() in text]
    return candidates[0] if candidates else ""


def summarize(rows: list[dict]) -> dict:
    groups = {"all": rows}
    groups.update({split: [r for r in rows if r["split"] == split] for split in SPLITS})
    groups.update({f"{split}_{language}": [r for r in rows if r["split"] == split and r["language"] == language]
                   for split in SPLITS for language in ("en", "id")})
    groups.update({f"{split}_{task}": [r for r in rows if r["split"] == split and r["task"] == task]
                   for split in SPLITS for task in ("attribute", "ownership", "action", "recall", "missing")})
    result = {}
    for name, group in groups.items():
        if not group:
            continue
        n = len(group)
        correct = sum(r["normalized_correct"] for r in group)
        result[name] = {"n": n, "exact": sum(r["exact_correct"] for r in group),
                        "normalized": correct, "accuracy": correct/n,
                        "wilson_95": wilson(correct, n),
                        "always_unknown": sum(r["always_unknown_correct"] for r in group),
                        "heuristic": sum(r["heuristic_correct"] for r in group),
                        "invalid": sum(r["invalid"] for r in group),
                        "empty": sum(r["empty"] for r in group)}
    return result


def evaluate(checkpoint: Path, foundation_manifest: Path, dataset_dir: Path,
             output: Path, *, max_new_tokens: int = 12) -> dict:
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(8)
    loaded = load_trained(checkpoint, foundation_manifest)
    valid_answers = {normalize(c) for pair in COLORS for c in pair} | {
        normalize(n) for n in NAMES + UNSEEN_NAMES + PET_NAMES} | {"unknown", "tidak diketahui"}
    rows = []
    for split in SPLITS:
        for case in read_split(dataset_dir, split):
            prompt = f"<|user|>Context: {case['context']}\nQuestion: {case['question']}\nAnswer:<|assistant|>"
            output_row = generate_text(loaded, prompt, max_new_tokens=max_new_tokens,
                                       greedy=True, stop_on_eod=True)
            raw = output_row["generated_text"]
            answer = case["answer"]
            norm = normalize(raw)
            rows.append({"id": case["id"], "split": split, "task": case["task"],
                         "language": case["language"], "prompt": prompt, "expected": answer,
                         "raw_output": raw, "generated_ids": output_row["generated_ids"],
                         "seconds": output_row["seconds"],
                         "exact_correct": raw == answer,
                         "normalized_correct": norm == normalize(answer),
                         "always_unknown_correct": normalize(answer) == (
                             "unknown" if case["language"] == "en" else "tidak diketahui"),
                         "heuristic_correct": normalize(heuristic(case)) == normalize(answer),
                         "invalid": norm not in valid_answers, "empty": not norm})
    prose = {}
    for language in ("en", "id"):
        tokens = open_tokens(foundation_manifest, loaded.manifest, f"validation_{language}")
        loss, evaluated = evaluate_loss(loaded.model, tokens, loaded.model.config.context_length,
                                        batch_size=8, max_batches=4)
        prose[language] = {"loss": loss, "perplexity": math.exp(loss), "tokens": evaluated}
    samples = []
    for prompt in ("The small dog walked", "One morning in the village", "Pada pagi hari", "Anak itu membawa"):
        sample = generate_text(loaded, prompt, max_new_tokens=24, greedy=True, stop_on_eod=True)
        samples.append({"prompt": prompt, "raw_output": sample["generated_text"]})
    speeds = [len(r["generated_ids"]) / r["seconds"] for r in rows if r["seconds"] > 0]
    result = {"checkpoint": str(checkpoint), "load_seconds": loaded.load_seconds,
              "checkpoint_bytes": loaded.checkpoint_bytes,
              "settings": {"greedy": True, "max_new_tokens": max_new_tokens,
                           "stop_on_eod": True, "threads": 8},
              "summary": summarize(rows), "prose": prose,
              "median_generation_tokens_per_second": statistics.median(speeds),
              "samples": samples, "rows": rows,
              "note": "Heuristic knows the task category but uses only context text; final test is not used for training selection."}
    write_json(output, result)
    return result
