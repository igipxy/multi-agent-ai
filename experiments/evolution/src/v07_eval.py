"""Frozen question-switch and fact-swap scoring with raw local generations."""
from __future__ import annotations

import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

from .common import write_json
from .dataset_generator import COLORS
from .dataset_verifier import read_split
from .evaluator import normalize, wilson
from .student_adapter import evaluate_loss, load_trained, open_tokens
from .v06_eval import color_mentions, diagnostic_logits, prompt_for
from .v07_data import EVALUATION


def heuristics(row: dict) -> dict[str, str]:
    language = 0 if row["language"] == "en" else 1
    colors = color_mentions(row)
    target = row["target"]
    unknown = "unknown" if language == 0 else "tidak diketahui"
    lexical = ""
    if target is not None:
        person = row["facts"]["entries"][target]["person"].casefold()
        for clause in row["context"].casefold().split(". "):
            if person in clause:
                candidates = [word[language] for word in COLORS if word[language] in clause]
                if len(candidates) == 1:
                    lexical = candidates[0]
                break
    return {"always_unknown": unknown, "most_common": COLORS[0][language],
            "first_attribute": colors[0] if colors else "", "last_attribute": colors[-1] if colors else "",
            "lexical_extraction": lexical}


def summarize(rows: list[dict]) -> dict:
    groups = {"all": rows}
    for split in EVALUATION:
        groups[split] = [row for row in rows if row["split"] == split]
        for language in ("en", "id"):
            groups[f"{split}_{language}"] = [row for row in groups[split] if row["language"] == language]
        for name, predicate in (("answerable", lambda row: row["target"] is not None),
                                ("missing", lambda row: row["target"] is None),
                                ("distractor", lambda row: len(row["facts"]["entries"]) == 3)):
            groups[f"{split}_{name}"] = [row for row in groups[split] if predicate(row)]
    output = {}
    for name, group in groups.items():
        if not group:
            continue
        n = len(group)
        correct = sum(row["normalized_correct"] for row in group)
        output[name] = {"n": n, "correct": correct, "accuracy": correct / n,
                        "wilson_95": wilson(correct, n), "exact": sum(row["exact_correct"] for row in group),
                        "invalid": sum(row["invalid"] for row in group),
                        "empty": sum(row["empty"] for row in group),
                        "unknown_predictions": sum(row["predicted_unknown"] for row in group),
                        "references": {key: sum(row["references"][key] for row in group)
                                       for key in ("always_unknown", "most_common", "first_attribute",
                                                   "last_attribute", "lexical_extraction")}}
    for kind, field in (("question_pairs", "question_pair_id"), ("fact_pairs", "fact_pair_id")):
        by_pair: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            if row[field]:
                by_pair[row[field]].append(row)
        for split in EVALUATION:
            pairs = [pair for key, pair in by_pair.items() if key.startswith(split + "-")]
            if not pairs:
                continue
            if any(len(pair) != 2 for pair in pairs):
                raise ValueError("Incomplete frozen evaluation pair")
            both = sum(all(row["normalized_correct"] for row in pair) for pair in pairs)
            changed = sum(pair[0]["normalized_output"] != pair[1]["normalized_output"] for pair in pairs)
            output[f"{split}_{kind}"] = {"n": len(pairs), "both_correct": both,
                                         "accuracy": both / len(pairs), "wilson_95": wilson(both, len(pairs)),
                                         "changed_output": changed}
    return output


def evaluate(checkpoint: Path, manifest: Path, data: Path, output: Path,
             *, splits: tuple[str, ...] = ("validation",), diagnostics: bool = False) -> dict:
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(8)
    loaded = load_trained(checkpoint, manifest)
    loaded.model.eval()
    from tinylm.src.generate import generate_text
    rows = []
    started = time.perf_counter()
    for split in splits:
        for row in read_split(data, split):
            prompt = prompt_for(row)
            predicted = generate_text(loaded, prompt, greedy=True, max_new_tokens=12, stop_on_eod=True)
            norm = normalize(predicted["generated_text"])
            answer = normalize(row["answer"])
            baseline = {key: normalize(value) == answer for key, value in heuristics(row).items()}
            valid = {normalize(colors[0 if row["language"] == "en" else 1]) for colors in COLORS}
            valid.add("unknown" if row["language"] == "en" else "tidak diketahui")
            item = {"id": row["id"], "split": split, "language": row["language"], "level": row["level"],
                    "target": row["target"], "facts": row["facts"],
                    "question_pair_id": row["question_pair_id"], "fact_pair_id": row["fact_pair_id"],
                    "prompt": prompt, "expected": row["answer"], "raw_output": predicted["generated_text"],
                    "generated_ids": predicted["generated_ids"], "seconds": predicted["seconds"],
                    "normalized_output": norm, "normalized_correct": norm == answer,
                    "exact_correct": predicted["generated_text"] == row["answer"],
                    "invalid": norm not in valid, "empty": not norm,
                    "predicted_unknown": norm in {"unknown", "tidak diketahui"}, "references": baseline}
            if diagnostics:
                item["logits"] = diagnostic_logits(loaded, row)
            rows.append(item)
    prose = {}
    for language in ("en", "id"):
        stream = open_tokens(manifest, loaded.manifest, f"validation_{language}")
        loss, count = evaluate_loss(loaded.model, stream, loaded.model.config.context_length, 8, max_batches=4)
        prose[language] = {"loss": loss, "perplexity": math.exp(loss), "tokens": count}
    samples = []
    for prompt in ("The small dog walked", "Pada pagi hari"):
        sample = generate_text(loaded, prompt, greedy=True, max_new_tokens=24, stop_on_eod=True)
        samples.append({"prompt": prompt, "raw_output": sample["generated_text"]})
    rates = [len(row["generated_ids"]) / row["seconds"] for row in rows if row["seconds"]]
    result = {"checkpoint": str(checkpoint), "load_seconds": loaded.load_seconds,
              "checkpoint_bytes": loaded.checkpoint_bytes, "duration_seconds": time.perf_counter() - started,
              "inference_tokens_per_second_median": statistics.median(rates),
              "settings": {"greedy": True, "max_new_tokens": 12, "stop_on_eod": True, "threads": 8},
              "summary": summarize(rows), "prose": prose, "samples": samples, "rows": rows}
    write_json(output, result)
    return result
