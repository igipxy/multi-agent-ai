"""Small frozen-validation diagnostic for unconverged v0.10 smoke checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiments.evolution.src.evaluator import normalize
from experiments.tinylm.src.generate import generate_text
from experiments.tinylm.src.tokenizer import file_sha256

from .corpus import ROOT
from .inference import load_study_checkpoint
from .study_b_probe import study


def evaluate(name: str, *, pairs_per_language: int = 10) -> dict:
    if name not in ("5m", "20m", "50m") or not 1 <= pairs_per_language <= 100:
        raise ValueError("Invalid model or diagnostic pair count")
    raw, manifest, frozen = study.verify_frozen()
    run = ROOT / "checkpoints" / f"{raw['id']}-smoke-{name}"
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    checkpoint = Path(summary["checkpoint"])
    if (summary["status"] != "complete" or summary["steps"] != 24 or
            file_sha256(checkpoint) != summary["checkpoint_sha256"]):
        raise ValueError("Only a verified complete smoke checkpoint can be evaluated")
    output = ROOT / "evaluations" / f"probe-b-{name}-{pairs_per_language}pairs.json"
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(raw["threads"][name])
    loaded = load_study_checkpoint(checkpoint, study.CORPUS)
    pairs = []
    counts = {"en": 0, "id": 0}
    source = ROOT / "datasets/context_v10/validation_pairs.jsonl"
    for line in source.read_text(encoding="utf-8").splitlines():
        pair = json.loads(line)
        language = pair["language"]
        if counts[language] < pairs_per_language:
            pairs.append(pair)
            counts[language] += 1
        if all(count == pairs_per_language for count in counts.values()):
            break
    if any(count != pairs_per_language for count in counts.values()):
        raise ValueError("Frozen validation lacks requested bilingual pairs")
    rows = []
    for pair in pairs:
        predictions = []
        for question, expected in zip(pair["questions"], pair["answers"], strict=True):
            prompt = f"<|user|>Context: {pair['context']}\nQuestion: {question}\nAnswer:<|assistant|>"
            generated = generate_text(loaded, prompt, greedy=True, max_new_tokens=12)
            predictions.append({"question": question, "expected": expected,
                                "raw_output": generated["generated_text"],
                                "generated_ids": generated["generated_ids"],
                                "correct": normalize(generated["generated_text"]) == normalize(expected)})
        rows.append({"id": pair["id"], "language": pair["language"],
                     "context": pair["context"], "predictions": predictions,
                     "both_correct": all(item["correct"] for item in predictions)})
    samples = []
    for prompt in ("The little girl walked", "Pada suatu pagi"):
        generated = generate_text(loaded, prompt, greedy=True, max_new_tokens=24)
        samples.append({"prompt": prompt, "raw_output": generated["generated_text"]})
    result = {"model": name, "dataset_sha256": file_sha256(study.CORPUS),
              "validation_pairs_sha256": file_sha256(source),
              "checkpoint_sha256": summary["checkpoint_sha256"],
              "settings": {"greedy": True, "max_new_tokens": 12,
                           "pairs_per_language": pairs_per_language},
              "counts": {"pairs": len(rows), "questions": len(rows) * 2,
                         "both_correct": sum(row["both_correct"] for row in rows),
                         "individual_correct": sum(p["correct"] for row in rows for p in row["predictions"]),
                         "english_pairs": counts["en"], "indonesian_pairs": counts["id"]},
              "samples": samples, "rows": rows,
              "confirmation_sealed": frozen["confirmation_sealed"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("5m", "20m", "50m"), required=True)
    parser.add_argument("--pairs-per-language", type=int, default=10)
    args = parser.parse_args()
    result = evaluate(args.model, pairs_per_language=args.pairs_per_language)
    print(json.dumps({"model": result["model"], **result["counts"]}, indent=2))


if __name__ == "__main__":
    main()
