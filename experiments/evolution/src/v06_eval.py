"""Strict grounding, counterfactual and language-loss evaluation for v0.6."""
from __future__ import annotations

import math
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from .common import write_json
from .dataset_generator import COLORS
from .evaluator import normalize, wilson
from .student_adapter import load_trained, open_tokens, evaluate_loss
from .v06_data import EVALUATION
from .dataset_verifier import read_split


def prompt_for(row: dict) -> str:
    return f"<|user|>Context: {row['context']}\nQuestion: {row['question']}\nAnswer:<|assistant|>"


def color_mentions(row: dict) -> list[str]:
    text = row["context"].casefold()
    language = 0 if row["language"] == "en" else 1
    spans = [(match.start(), word) for words in COLORS for word in (words[language],)
             for match in re.finditer(r"\b" + re.escape(word) + r"\b", text)]
    return [word for _, word in sorted(spans)]


def references(row: dict) -> dict[str, str]:
    unknown = "unknown" if row["language"] == "en" else "tidak diketahui"
    colors = color_mentions(row)
    common = COLORS[0][0 if row["language"] == "en" else 1]
    return {"always_unknown": unknown, "most_common": common,
            "first_attribute": colors[0] if colors else "",
            "last_attribute": colors[-1] if colors else "",
            "lexical": colors[0] if len(colors) == 1 else
                (colors[0] if row["template"] == 0 else colors[-1]) if colors else ""}


def summarize(rows: list[dict]) -> dict:
    groups = {"all": rows}
    groups.update({split: [r for r in rows if r["split"] == split] for split in EVALUATION})
    groups.update({f"{split}_{lang}": [r for r in rows if r["split"] == split and r["language"] == lang]
                   for split in EVALUATION for lang in ("en", "id")})
    groups.update({f"{split}_{kind}": [r for r in rows if r["split"] == split and
                    (r["level"] == 4 if kind == "missing" else r["level"] != 4)]
                   for split in EVALUATION for kind in ("answerable", "missing")})
    groups.update({f"{split}_level{level}": [r for r in rows if r["split"] == split and r["level"] == level]
                   for split in EVALUATION for level in (1, 2, 3, 4)})
    output = {}
    for name, group in groups.items():
        if not group:
            continue
        n = len(group)
        correct = sum(r["normalized_correct"] for r in group)
        output[name] = {"n": n, "correct": correct, "accuracy": correct / n,
                        "wilson_95": wilson(correct, n), "exact": sum(r["exact_correct"] for r in group),
                        "empty": sum(r["empty"] for r in group),
                        "invalid": sum(r["invalid"] for r in group),
                        "unknown_predictions": sum(r["predicted_unknown"] for r in group),
                        "references": {key: sum(v[key] for v in (r["references"] for r in group))
                                       for key in ("always_unknown", "most_common", "first_attribute", "last_attribute", "lexical")}}
    paired: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["pair_id"]:
            paired[row["pair_id"]].append(row)
    for split in EVALUATION:
        pairs = [pair for key, pair in paired.items() if key.startswith(split + "-pair-")]
        if not pairs:
            continue
        both = sum(len(pair) == 2 and all(r["normalized_correct"] for r in pair) for pair in pairs)
        changed = sum(len(pair) == 2 and pair[0]["normalized_output"] != pair[1]["normalized_output"] for pair in pairs)
        output[f"{split}_pairs"] = {"n": len(pairs), "both_correct": both,
                                     "paired_accuracy": both / len(pairs), "changed_answer": changed,
                                     "changed_fraction": changed / len(pairs)}
    return output


@torch.no_grad()
def diagnostic_logits(loaded, row: dict) -> dict:
    prompt_ids = loaded.tokenizer.encode(prompt_for(row), add_special_tokens=False).ids
    if len(prompt_ids) >= loaded.model.config.context_length:
        raise ValueError("Prompt reaches context boundary")
    logits, _ = loaded.model(torch.tensor([prompt_ids], dtype=torch.long))
    probability = torch.softmax(logits[0, -1].float(), dim=-1)
    true_ids = loaded.tokenizer.encode(row["answer"], add_special_tokens=False).ids
    unknown = "unknown" if row["language"] == "en" else "tidak diketahui"
    unknown_ids = loaded.tokenizer.encode(unknown, add_special_tokens=False).ids
    entropy = float(-(probability * probability.clamp_min(1e-12).log()).sum())
    return {"first_answer_token_probability": float(probability[true_ids[0]]),
            "first_unknown_token_probability": float(probability[unknown_ids[0]]),
            "first_token_entropy_nats": entropy, "prompt_tokens": len(prompt_ids),
            "answer_token_count": len(true_ids)}


def evaluate(checkpoint: Path, manifest: Path, data_dir: Path, output: Path,
             *, splits: tuple[str, ...] = EVALUATION, diagnostics: bool = False) -> dict:
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(8)
    loaded = load_trained(checkpoint, manifest)
    loaded.model.eval()
    from tinylm.src.generate import generate_text
    rows = []
    started = time.perf_counter()
    for split in splits:
        for row in read_split(data_dir, split):
            prompt = prompt_for(row)
            prediction = generate_text(loaded, prompt, greedy=True, max_new_tokens=12, stop_on_eod=True)
            norm = normalize(prediction["generated_text"])
            answer = normalize(row["answer"])
            refs = {k: normalize(v) == answer for k, v in references(row).items()}
            valid = {normalize(words[0 if row["language"] == "en" else 1]) for words in COLORS}
            valid.add("unknown" if row["language"] == "en" else "tidak diketahui")
            item = {"id": row["id"], "split": split, "language": row["language"],
                    "level": row["level"], "pair_id": row["pair_id"], "variant": row["variant"],
                    "prompt": prompt, "expected": row["answer"], "raw_output": prediction["generated_text"],
                    "generated_ids": prediction["generated_ids"], "seconds": prediction["seconds"],
                    "normalized_output": norm, "normalized_correct": norm == answer,
                    "exact_correct": prediction["generated_text"] == row["answer"],
                    "predicted_unknown": norm in {"unknown", "tidak diketahui"},
                    "empty": not norm, "invalid": norm not in valid, "references": refs}
            if diagnostics:
                item["logits"] = diagnostic_logits(loaded, row)
            rows.append(item)
    prose = {}
    for lang in ("en", "id"):
        tokens = open_tokens(manifest, loaded.manifest, f"validation_{lang}")
        loss, count = evaluate_loss(loaded.model, tokens, loaded.model.config.context_length, 8, max_batches=4)
        prose[lang] = {"loss": loss, "perplexity": math.exp(loss), "tokens": count}
    samples = []
    for prompt in ("The small dog walked", "Pada pagi hari"):
        sample = generate_text(loaded, prompt, greedy=True, max_new_tokens=24, stop_on_eod=True)
        samples.append({"prompt": prompt, "raw_output": sample["generated_text"]})
    speeds = [len(r["generated_ids"]) / r["seconds"] for r in rows if r["seconds"]]
    result = {"checkpoint": str(checkpoint), "load_seconds": loaded.load_seconds,
              "checkpoint_bytes": loaded.checkpoint_bytes, "duration_seconds": time.perf_counter() - started,
              "inference_tokens_per_second_median": statistics.median(speeds),
              "settings": {"greedy": True, "max_new_tokens": 12, "stop_on_eod": True, "threads": 8},
              "summary": summarize(rows), "prose": prose, "samples": samples, "rows": rows}
    write_json(output, result)
    return result
