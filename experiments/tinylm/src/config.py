"""Validated YAML configurations for the three baseline models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    n_layers: int
    d_model: int
    n_heads: int
    d_ff: int
    context_length: int

    def __post_init__(self) -> None:
        if min(asdict(self).values()) <= 0:
            raise ValueError("All model dimensions must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.vocab_size > 65535:
            raise ValueError("Packed uint16 tokens require vocab_size <= 65535")


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    threads: int
    batch_size: int
    gradient_accumulation: int
    max_steps: int
    learning_rate: float
    min_lr_ratio: float
    warmup_steps: int
    grad_clip: float
    eval_interval: int
    save_interval: int

    def __post_init__(self) -> None:
        if self.seed < 0 or min(self.threads, self.batch_size, self.gradient_accumulation,
                                self.max_steps, self.eval_interval, self.save_interval) <= 0:
            raise ValueError("Invalid training count or seed")
        if self.learning_rate <= 0 or not 0 <= self.min_lr_ratio <= 1 or self.grad_clip <= 0:
            raise ValueError("Invalid learning rate, minimum ratio, or clip norm")
        if not 0 <= self.warmup_steps < self.max_steps:
            raise ValueError("warmup_steps must be in [0, max_steps)")


def load_config(path: Path) -> tuple[str, ModelConfig, TrainConfig]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {"name", "model", "training"}:
        raise ValueError("Config must contain name, model, and training only")
    return str(raw["name"]), ModelConfig(**raw["model"]), TrainConfig(**raw["training"])
