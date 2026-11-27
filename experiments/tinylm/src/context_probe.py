"""Measure 128/256-token CPU steps without creating or replacing checkpoints."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .config import ModelConfig
from .model import TinyLM
from .train import process_peak_bytes
from .utils import atomic_json


def expanded_model(checkpoint: Path, context: int) -> TinyLM:
    source = load_checkpoint(checkpoint)
    original = ModelConfig(**source["config"]["model"])
    if context < original.context_length:
        raise ValueError("This probe only supports equal or expanded context")
    target = TinyLM(ModelConfig(**{**asdict(original), "context_length": context}))
    weights = source["model"]
    copied = {key: value for key, value in weights.items() if key != "position_embedding.weight"}
    target.load_state_dict(copied, strict=False)
    with torch.no_grad():
        old = weights["position_embedding.weight"]
        target.position_embedding.weight[:len(old)].copy_(old)
        # Probe initialization only. Beyond 128 positions require actual training.
        if context > len(old):
            target.position_embedding.weight[len(old):].copy_(old[torch.arange(context - len(old)) % len(old)])
    return target


def probe(checkpoint: Path, context: int, steps: int = 12, batch_size: int = 4) -> dict:
    if steps < 2 or batch_size < 1:
        raise ValueError("Need at least two steps and one batch item")
    torch.set_num_threads(8)
    model = expanded_model(checkpoint, context)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, foreach=False)
    generator = torch.Generator().manual_seed(2026)
    times = []
    for _ in range(steps):
        x = torch.randint(model.config.vocab_size, (batch_size, context), generator=generator)
        y = torch.randint(model.config.vocab_size, (batch_size, context), generator=generator)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()
        times.append(time.perf_counter() - start)
    measured = times[1:]
    return {"context": context, "steps": steps, "batch_size": batch_size,
            "parameter_count": model.parameter_count,
            "median_step_seconds_excluding_warmup": statistics.median(measured),
            "median_tokens_per_second_excluding_warmup": batch_size * context / statistics.median(measured),
            "peak_process_ram_bytes": process_peak_bytes(),
            "warning": "256-token positions above 127 were copied only for timing; no 256-token model was trained or evaluated for quality."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--context", type=int, choices=(128, 256), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = probe(args.checkpoint, args.context)
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
