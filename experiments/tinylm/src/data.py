"""Memory-mapped packed token streams and reproducible window sampling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .tokenizer import file_sha256


def load_manifest(path: Path, expected_vocab_size: int | None = None) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if expected_vocab_size is not None and manifest["vocab_size"] != expected_vocab_size:
        raise ValueError("Dataset tokenizer vocabulary does not match model")
    tokenizer_path = path.parent / manifest["tokenizer_path"]
    if file_sha256(tokenizer_path) != manifest["tokenizer_sha256"]:
        raise ValueError("Tokenizer hash mismatch in dataset manifest")
    for split, entry in manifest["packed"].items():
        packed_path = path.parent / entry["path"]
        if file_sha256(packed_path) != entry["sha256"]:
            raise ValueError(f"Packed {split} token hash mismatch")
        if packed_path.stat().st_size != entry["tokens"] * 2:
            raise ValueError(f"Packed {split} token count mismatch")
    sets = [set(hashes) for hashes in manifest["split_document_sha256"].values()]
    if any(sets[i] & sets[j] for i in range(len(sets)) for j in range(i + 1, len(sets))):
        raise ValueError("Exact document appears in multiple splits")
    return manifest


def open_tokens(manifest_path: Path, manifest: dict, split: str) -> np.memmap:
    path = manifest_path.parent / manifest["packed"][split]["path"]
    return np.memmap(path, dtype="<u2", mode="r")


def batch_at(tokens: np.memmap, starts: np.ndarray, context: int) -> tuple[torch.Tensor, torch.Tensor]:
    if len(tokens) < context + 1 or np.any(starts < 0) or np.any(starts + context >= len(tokens)):
        raise ValueError("Window start or context exceeds packed token stream")
    windows = np.stack([tokens[int(start):int(start) + context + 1] for start in starts])
    return (torch.from_numpy(windows[:, :-1].astype(np.int64)),
            torch.from_numpy(windows[:, 1:].astype(np.int64)))


def random_batch(tokens: np.memmap, batch_size: int, context: int,
                 rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    if len(tokens) < context + 1:
        raise ValueError("Packed token stream is shorter than context + 1")
    starts = rng.integers(0, len(tokens) - context, size=batch_size)
    return batch_at(tokens, starts, context)


@torch.no_grad()
def evaluate_loss(model, tokens: np.memmap, context: int, batch_size: int,
                  max_batches: int | None = None) -> tuple[float, int]:
    was_training = model.training
    model.eval()
    try:
        starts = np.arange(0, len(tokens) - context, context, dtype=np.int64)
        if max_batches is not None:
            starts = starts[:max_batches * batch_size]
        if not len(starts):
            raise ValueError("Validation/test stream is too short for one context window")
        total, seen = 0.0, 0
        for offset in range(0, len(starts), batch_size):
            chosen = starts[offset:offset + batch_size]
            x, y = batch_at(tokens, chosen, context)
            _, loss = model(x, y)
            total += float(loss.item()) * len(chosen)
            seen += len(chosen)
        return total / seen, seen * context
    finally:
        model.train(was_training)
