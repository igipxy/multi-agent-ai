"""Independent frozen contextual and prose evaluation for scaling checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiments.evolution.src.v07_eval import evaluate as free_evaluate
from experiments.evolution.src.v08_eval import evaluate as rank_evaluate
from experiments.tinylm.src.data import evaluate_loss, open_tokens
from experiments.tinylm.src.generate import load_trained
from .study import ROOT, atomic_json, verify_frozen, verify_balanced_schedule


def evaluate(name: str) -> dict:
    raw, foundation, manifest = verify_frozen()
    verify_balanced_schedule(manifest)
    run = ROOT / "checkpoints" / f"{raw['id']}-balanced-{name}"
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "complete" or summary["processed_tokens"] != 99_840:
        raise ValueError("Only a complete equal-token checkpoint can be evaluated")
    output = ROOT / "evaluations" / name
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    checkpoint = Path(summary["checkpoint"])
    data = ROOT / "datasets" / "context_v09"
    free = free_evaluate(checkpoint, foundation, data, output / "validation_free.json",
                         splits=("validation",))
    rank = rank_evaluate(checkpoint, foundation, data, output / "validation_rank.json",
                         splits=("validation",))
    record = {"name": name, "checkpoint_sha256": summary["checkpoint_sha256"],
              "validation_prose": free["prose"], "validation_context": free["summary"],
              "validation_ranking": rank["summary"],
              "inference_tokens_per_second_median": free["inference_tokens_per_second_median"],
              "load_seconds": free["load_seconds"], "raw_predictions": str(output / "validation_free.json"),
              "test_sealed": True, "confirmation_sealed": True}
    atomic_json(output / "summary.json", record)
    return record


def test_prose(name: str) -> dict:
    """Open frozen prose test once after validation model selection; context confirmation stays sealed."""
    raw, foundation, manifest = verify_frozen()
    selection = json.loads((ROOT / "evaluations" / "selection.json").read_text(encoding="utf-8"))
    if selection["finalized_before_test"] is not True:
        raise ValueError("Finalize validation selection before opening prose test")
    output = ROOT / "evaluations" / name / "prose_test.json"
    if output.exists():
        raise FileExistsError(output)
    checkpoint = ROOT / "checkpoints" / f"{raw['id']}-balanced-{name}" / "step_000195.pt"
    torch.set_num_threads(8)
    loaded = load_trained(checkpoint, foundation)
    results = {}
    for language in ("en", "id"):
        stream = open_tokens(foundation, manifest, f"test_{language}")
        loss, tokens = evaluate_loss(loaded.model, stream, 256, 2, max_batches=4)
        results[language] = {"cross_entropy": loss, "perplexity": __import__("math").exp(loss),
                             "tokens": tokens}
    atomic_json(output, {"name": name, "test_prose": results, "context_confirmation_sealed": True})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validation", "prose-test"))
    parser.add_argument("--model", choices=("5m", "20m", "50m"), required=True)
    args = parser.parse_args()
    result = evaluate(args.model) if args.action == "validation" else test_prose(args.model)
    print(json.dumps(result if args.action == "prose-test" else {
        "name": result["name"], "validation_prose": result["validation_prose"],
        "validation_question_pairs": result["validation_context"]["validation_question_pairs"],
        "validation_rank_pairs": result["validation_ranking"]["validation_all"],
        "inference_tokens_per_second_median": result["inference_tokens_per_second_median"]}, indent=2))


if __name__ == "__main__":
    main()
