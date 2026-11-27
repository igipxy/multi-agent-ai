"""Local hashes, atomic metadata writes, and deterministic random seeds."""

from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import psutil
import torch


ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix=".pending-", suffix=".json", delete=False) as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        pending = Path(handle.name)
    os.replace(pending, path)


def rss_bytes() -> int:
    return psutil.Process().memory_info().rss
