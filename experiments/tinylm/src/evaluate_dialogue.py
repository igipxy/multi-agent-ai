"""Full held-out DailyDialog assistant-response loss for a fixed checkpoint."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .generate import load_trained
from .tokenizer import file_sha256
from .train_dialogue import answer_loss, examples
from .utils import atomic_json


def evaluate(checkpoint: Path, model_manifest: Path, dialogue_manifest: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(8)
    loaded = load_trained(checkpoint, model_manifest)
    manifest = json.loads(dialogue_manifest.read_text(encoding="utf-8"))
    losses = {}
    for split in ("validation", "test"):
        entry = manifest["files"][split]
        path = dialogue_manifest.parent / entry["path"]
        if file_sha256(path) != entry["sha256"]:
            raise ValueError(f"Dialogue {split} hash mismatch")
        items, stats = examples(path, loaded.tokenizer, loaded.model.config.context_length)
        loss = answer_loss(loaded.model, items, loaded.tokenizer.token_to_id("<|endofdoc|>"),
                           limit=len(items))
        losses[split] = {"cross_entropy": loss, "perplexity": math.exp(loss), **stats}
    result = {"checkpoint": str(checkpoint.resolve()),
              "dialogue_manifest_sha256": file_sha256(dialogue_manifest),
              "losses": losses, "license": manifest["license"]}
    atomic_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--dialogue-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.checkpoint, args.model_manifest,
                              args.dialogue_manifest, args.output), indent=2))


if __name__ == "__main__":
    main()
