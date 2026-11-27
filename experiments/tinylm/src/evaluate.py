"""Separate held-out loss, perplexity, and frozen qualitative sample evaluation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .data import evaluate_loss, open_tokens
from .generate import generate_text, load_trained
from .train import process_peak_bytes
from .utils import ROOT, atomic_json


FROZEN_PROMPTS = ("Once upon a time", "The little boy found",
                  "One morning in the forest", "Pada suatu hari", "Seekor kucing sedang")


def evaluate(checkpoint: Path, manifest_path: Path, output: Path,
             max_batches: int | None = None,
             cross_dataset: bool = False) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation: {output}")
    loaded = load_trained(checkpoint, manifest_path,
                          allow_new_dataset_for_evaluation=cross_dataset)
    context = loaded.model.config.context_length
    losses = {}
    for split in ("train", "validation", "test"):
        tokens = open_tokens(manifest_path, loaded.manifest, split)
        loss, evaluated = evaluate_loss(loaded.model, tokens, context, 4, max_batches)
        losses[split] = {"cross_entropy": loss, "perplexity": math.exp(loss),
                         "evaluated_tokens": evaluated,
                         "full_split": max_batches is None}
    samples = []
    for prompt in FROZEN_PROMPTS:
        samples.append(generate_text(loaded, prompt, max_new_tokens=32,
                                     greedy=True, stop_on_eod=True))
    result = {"checkpoint": str(checkpoint), "manifest": str(manifest_path),
              "parameter_count": loaded.model.parameter_count,
              "checkpoint_bytes": loaded.checkpoint_bytes,
              "model_loading_seconds": loaded.load_seconds,
              "peak_process_ram_bytes": process_peak_bytes(),
              "losses": losses, "samples": samples,
              "limitations": ["Qualitative text is saved exactly; early output may be nonsensical.",
                              "English-only real-text training cannot establish Indonesian ability.",
                              "Synthetic debug loss is not real-world language quality."]}
    atomic_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-batches", type=int, default=0, help="0 means full split")
    parser.add_argument("--cross-dataset", action="store_true",
                        help="Evaluate on a new manifest with the exact same tokenizer hash")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(8)
    result = evaluate(args.checkpoint.resolve(), args.manifest.resolve(), args.output.resolve(),
                      max_batches=args.max_batches or None,
                      cross_dataset=args.cross_dataset)
    print(json.dumps({"losses": result["losses"], "samples": result["samples"],
                      "output": str(args.output)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
