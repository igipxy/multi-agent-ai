"""Load v0.10 study checkpoints through the existing TinyLM generation API."""
from __future__ import annotations

import time
from pathlib import Path

from experiments.tinylm.src.checkpoint import load_checkpoint
from experiments.tinylm.src.config import ModelConfig
from experiments.tinylm.src.generate import LoadedModel
from experiments.tinylm.src.model import TinyLM
from experiments.tinylm.src.tokenizer import file_sha256, load_tokenizer

from .corpus import verify as verify_corpus


def load_study_checkpoint(checkpoint: Path, manifest_path: Path) -> LoadedModel:
    start = time.perf_counter()
    manifest = verify_corpus(manifest_path)
    state = load_checkpoint(checkpoint)
    identity = state["dataset_identity"]
    if identity.get("corpus_manifest_sha256") != file_sha256(manifest_path):
        raise ValueError("Checkpoint belongs to another corpus version")
    if identity.get("tokenizer_sha256") != manifest["tokenizer_sha256"]:
        raise ValueError("Checkpoint tokenizer hash mismatch")
    config = ModelConfig(**state["config"]["model"])
    if config.vocab_size != manifest["vocab_size"]:
        raise ValueError("Model vocabulary does not match tokenizer")
    tokenizer = load_tokenizer(manifest_path.parent / manifest["tokenizer_path"],
                               config.vocab_size, manifest["tokenizer_sha256"])
    model = TinyLM(config).cpu()
    model.load_state_dict(state["model"])
    model.eval()
    return LoadedModel(model, tokenizer, manifest,
                       time.perf_counter() - start, checkpoint.stat().st_size)
