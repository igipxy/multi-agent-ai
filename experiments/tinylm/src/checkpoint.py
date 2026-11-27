"""Atomic versioned PyTorch checkpoints and strict local reload validation."""

from __future__ import annotations

import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from .utils import atomic_json


def save_checkpoint(run_dir: Path, step: int, model, optimizer, scheduler,
                    config: dict, dataset_identity: dict, sampling_rng: np.random.Generator) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    destination = run_dir / f"step_{step:06d}.pt"
    if destination.exists():
        raise FileExistsError(f"Checkpoint already exists: {destination}")
    state = {"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict(), "config": config,
             "dataset_identity": dataset_identity,
             "rng": {"python": random.getstate(), "numpy_global": np.random.get_state(),
                     "sampling": sampling_rng.bit_generator.state, "torch": torch.get_rng_state()}}
    with tempfile.NamedTemporaryFile(dir=run_dir, prefix=".pending-", suffix=".pt", delete=False) as handle:
        pending = Path(handle.name)
    try:
        torch.save(state, pending)
        os.replace(pending, destination)
    finally:
        pending.unlink(missing_ok=True)
    atomic_json(run_dir / "latest.json", {"checkpoint": destination.name, "step": step})
    return destination


def load_checkpoint(path: Path, *, config: dict | None = None,
                    dataset_identity: dict | None = None) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint is missing: {path}")
    # Only load checkpoints created locally by this project; PyTorch files use pickle.
    state = torch.load(path, map_location="cpu", weights_only=False)
    required = {"step", "model", "optimizer", "scheduler", "config", "dataset_identity", "rng"}
    if not isinstance(state, dict) or not required.issubset(state):
        raise ValueError("Checkpoint is incomplete or not a TinyLM training checkpoint")
    if config is not None and state["config"] != config:
        raise ValueError("Checkpoint training/model configuration differs from this run")
    if dataset_identity is not None and state["dataset_identity"] != dataset_identity:
        raise ValueError("Checkpoint dataset or tokenizer hash differs from this run")
    return state


def restore_rng(state: dict, sampling_rng: np.random.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy_global"])
    sampling_rng.bit_generator.state = state["sampling"]
    torch.set_rng_state(state["torch"])
