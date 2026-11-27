"""Evaluate frozen context cases with exact outputs and simple baselines."""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import torch

from .context_v04 import load_split, prompt
from .generate import generate_text, load_trained
from .utils import atomic_json

EVAL_SPLITS = ("validation", "test_id", "test_combinations", "test_templates", "test_names")


def normalize(text: str) -> str:
    text = (text.split("<|endofdoc|>", 1)[0].splitlines() or [""])[0].strip().casefold()
    return re.sub(r"[^\w ]", "", " ".join(text.split()))


def score(output: str, answer: str) -> dict:
    normalized = normalize(output)
    expected = normalize(answer)
    return {"exact": output == answer, "normalized": normalized == expected,
            "complete": normalized.startswith(expected) and bool(expected),
            "empty": not normalized, "repeated": bool(re.search(r"\b(\w+)\s+\1\s+\1\b", normalized))}


def heuristic(row: dict) -> str:
    """A weak baseline: always copy the last color mention; no parsing of question."""
    words = ("red", "blue", "green", "yellow", "black", "white") if row["language"] == "en" else (
        "merah", "biru", "hijau", "kuning", "hitam", "putih")
    context = row["context"].casefold()
    hits = [(context.rfind(word), word) for word in words if word in context]
    return max(hits)[1] if hits else ""


def evaluate(checkpoint: Path, manifest: Path, data_dir: Path, output: Path,
             *, splits: tuple[str, ...] = EVAL_SPLITS, max_new_tokens: int = 12,
             limit: int | None = None) -> dict:
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(8)
    loaded = load_trained(checkpoint, manifest)
    all_rows = []
    for split in splits:
        cases = load_split(data_dir, split)
        if limit is not None:
            cases = cases[:limit]
        majority = collections.Counter(r["answer"] for r in cases).most_common(1)[0][0]
        for row in cases:
            result = generate_text(loaded, prompt(row), max_new_tokens=max_new_tokens,
                                   greedy=True, stop_on_eod=True)
            raw = result["generated_text"]
            all_rows.append({"split": split, "language": row["language"], "task": row["task"],
                             "context": row["context"], "question": row["question"],
                             "expected": row["answer"], "prompt": prompt(row), "raw_output": raw,
                             "generated_ids": result["generated_ids"], "metrics": score(raw, row["answer"]),
                             "majority_correct": normalize(majority) == normalize(row["answer"]),
                             "last_color_correct": normalize(heuristic(row)) == normalize(row["answer"]),
                             "seconds": result["seconds"]})
    aggregates = {}
    for key, subset in [(s, [r for r in all_rows if r["split"] == s]) for s in splits] + [
            (f"{s}_{l}", [r for r in all_rows if r["split"] == s and r["language"] == l])
            for s in splits for l in ("en", "id")] + [
            (f"{s}_{task}", [r for r in all_rows if r["split"] == s and r["task"] == task])
            for s in splits for task in ("color", "owner", "missing")]:
        aggregates[key] = {"n": len(subset), **{metric: sum(r["metrics"][metric] for r in subset)
                            for metric in ("exact", "normalized", "complete", "empty", "repeated")},
                           "majority": sum(r["majority_correct"] for r in subset),
                           "last_color": sum(r["last_color_correct"] for r in subset)}
    payload = {"checkpoint": str(checkpoint), "settings": {"greedy": True,
               "max_new_tokens": max_new_tokens, "stop_on_eod": True},
               "aggregates": aggregates, "rows": all_rows,
               "caveat": "Exact-match scoring is conservative; inspect raw outputs for ambiguous cases."}
    atomic_json(output, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=list(EVAL_SPLITS))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.manifest, args.data_dir, args.output,
                      splits=tuple(args.splits), limit=args.limit)
    print(json.dumps(result["aggregates"], indent=2))


if __name__ == "__main__":
    main()
