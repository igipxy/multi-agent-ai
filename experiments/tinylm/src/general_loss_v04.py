"""Compare identical held-out v0.3 prose windows before and after context tuning."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .data import evaluate_loss, open_tokens
from .generate import load_trained
from .utils import atomic_json


def compare(checkpoints: list[Path], manifest: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(8)
    results = {}
    for checkpoint in checkpoints:
        loaded = load_trained(checkpoint, manifest)
        losses = {}
        for language in ("en", "id"):
            tokens = open_tokens(manifest, loaded.manifest, f"validation_{language}")
            losses[language], evaluated = evaluate_loss(loaded.model, tokens,
                loaded.model.config.context_length, batch_size=8, max_batches=4)
            losses[f"{language}_evaluated_tokens"] = evaluated
        results[str(checkpoint)] = losses
    atomic_json(output, results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.checkpoints, args.manifest, args.output), indent=2))


if __name__ == "__main__":
    main()
