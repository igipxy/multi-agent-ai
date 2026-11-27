"""Check memorization of the exact fixed synthetic training window after reload."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import batch_at, open_tokens
from .generate import load_trained
from .utils import atomic_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    loaded = load_trained(args.checkpoint.resolve(), args.manifest.resolve())
    tokens = open_tokens(args.manifest.resolve(), loaded.manifest, "train")
    x, y = batch_at(tokens, np.array([0], dtype=np.int64), loaded.model.config.context_length)
    with torch.no_grad():
        logits, loss = loaded.model(x, y)
    correct = int((logits.argmax(dim=-1) == y).sum().item())
    result = {"checkpoint": str(args.checkpoint.resolve()),
              "fixed_window_cross_entropy": float(loss.item()),
              "teacher_forced_next_token_correct": correct,
              "teacher_forced_next_token_total": y.numel(),
              "accuracy": correct / y.numel(),
              "note": "Teacher-forced fixed training window only; this is memorization, not generalization."}
    atomic_json(args.output.resolve(), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
