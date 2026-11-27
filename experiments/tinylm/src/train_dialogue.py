"""Bounded assistant-only SFT pilot on reviewed, conversation-split JSONL."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint import save_checkpoint
from .generate import load_trained
from .instruction_data import encode_assistant_only, validate_instruction_file
from .tokenizer import file_sha256
from .train import process_peak_bytes
from .utils import ROOT, atomic_json, set_seed


def examples(path: Path, tokenizer, context: int) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], dict]:
    validate_instruction_file(path)
    accepted = []
    skipped = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        try:
            accepted.append(encode_assistant_only(row, tokenizer, context))
        except ValueError as error:
            if "prediction positions" not in str(error):
                raise
            skipped += 1
    if not accepted:
        raise ValueError(f"No usable short exchanges in {path}")
    return accepted, {"accepted": len(accepted), "skipped_context": skipped}


def batch(items: list[tuple[torch.Tensor, torch.Tensor]], indices: list[int], pad_id: int):
    chosen = [items[i] for i in indices]
    width = max(len(x) for x, _ in chosen)
    x_batch = torch.full((len(chosen), width), pad_id, dtype=torch.long)
    y_batch = torch.full((len(chosen), width), -100, dtype=torch.long)
    for row, (x, y) in enumerate(chosen):
        x_batch[row, :len(x)] = x
        y_batch[row, :len(y)] = y
    return x_batch, y_batch


@torch.no_grad()
def answer_loss(model, items, pad_id: int, limit: int = 64) -> float:
    was_training = model.training
    model.eval()
    weighted, count = 0.0, 0
    try:
        for start in range(0, min(len(items), limit), 8):
            x, y = batch(items, list(range(start, min(start + 8, len(items), limit))), pad_id)
            _, loss = model(x, y)
            n = int((y != -100).sum())
            weighted += float(loss.item()) * n
            count += n
        return weighted / count
    finally:
        model.train(was_training)


def train(source_checkpoint: Path, model_manifest: Path, dialogue_manifest: Path,
          run_name: str, *, steps: int = 200, max_wall_seconds: float = 180) -> dict:
    if not 1 <= steps <= 500 or not 0 < max_wall_seconds <= 900:
        raise ValueError("SFT pilot must be 1-500 steps and at most 900 seconds")
    run_dir = ROOT / "results" / "runs" / run_name
    if any(part in run_name for part in ("/", "\\", "..", ":")) or not run_name:
        raise ValueError("Unsafe run name")
    if run_dir.exists():
        raise FileExistsError(run_dir)
    dm = json.loads(dialogue_manifest.read_text(encoding="utf-8"))
    if dm["license"] != "CC BY-NC-SA 4.0; noncommercial and share-alike restrictions apply":
        raise ValueError("Unexpected dialogue license; review provenance")
    for split in ("train", "validation", "test"):
        entry = dm["files"][split]
        if file_sha256(dialogue_manifest.parent / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Dialogue {split} hash mismatch")
    set_seed(2026, 8)
    loaded = load_trained(source_checkpoint, model_manifest)
    model, tokenizer = loaded.model, loaded.tokenizer
    context = model.config.context_length
    train_items, train_stats = examples(dialogue_manifest.parent / dm["files"]["train"]["path"], tokenizer, context)
    val_items, val_stats = examples(dialogue_manifest.parent / dm["files"]["validation"]["path"], tokenizer, context)
    pad_id = tokenizer.token_to_id("<|endofdoc|>")
    initial_val = answer_loss(model, val_items, pad_id)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002, foreach=False)
    model.train()
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, step / steps))))
    config = {"name": "TinyLM-1M-v0.2-dialogue-pilot", "model": vars(model.config),
              "training": {"steps": steps, "batch_size": 8, "learning_rate": 0.0002,
                           "seed": 2026, "threads": 8, "answer_only_loss": True},
              "initialized_from": {"checkpoint": str(source_checkpoint.resolve()),
                                   "sha256": file_sha256(source_checkpoint)}}
    model_identity = loaded.manifest
    identity = {"manifest_sha256": file_sha256(model_manifest),
                "tokenizer_sha256": model_identity["tokenizer_sha256"],
                "packed_sha256": {key: value["sha256"] for key, value in model_identity["packed"].items()},
                "dialogue_manifest_sha256": file_sha256(dialogue_manifest),
                "dialogue_files_sha256": {key: value["sha256"] for key, value in dm["files"].items()}}
    run_dir.mkdir(parents=True)
    sampling_rng = np.random.default_rng(2026)
    started = time.perf_counter()
    step = 0
    last_loss = None
    with (run_dir / "train.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, steps + 1):
            if time.perf_counter() - started >= max_wall_seconds:
                step -= 1
                break
            indices = sampling_rng.integers(0, len(train_items), 8).tolist()
            x, y = batch(train_items, indices, pad_id)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(x, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite SFT loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            last_loss = float(loss.item())
            row = {"step": step, "train_answer_loss": last_loss,
                   "answer_tokens": int((y != -100).sum()), "wall_seconds": time.perf_counter() - started}
            if step % 50 == 0 or step == steps:
                row["validation_answer_loss"] = answer_loss(model, val_items, pad_id)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if step % 100 == 0:
                print(f"step={step} answer_loss={last_loss:.4f} val={row.get('validation_answer_loss')}", flush=True)
    if step < 1:
        raise TimeoutError("No SFT steps finished")
    checkpoint = save_checkpoint(run_dir, step, model, optimizer, scheduler,
                                 config, identity, sampling_rng)
    result = {"checkpoint": str(checkpoint.resolve()), "completed_steps": step,
              "initial_validation_answer_loss": initial_val,
              "final_validation_answer_loss": answer_loss(model, val_items, pad_id),
              "last_train_answer_loss": last_loss, "wall_seconds": time.perf_counter() - started,
              "peak_process_ram_bytes": process_peak_bytes(),
              "checkpoint_bytes": checkpoint.stat().st_size,
              "train_examples": train_stats, "validation_examples": val_stats,
              "source_checkpoint_sha256": file_sha256(source_checkpoint),
              "dialogue_manifest_sha256": file_sha256(dialogue_manifest),
              "license": dm["license"]}
    atomic_json(run_dir / "summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--dialogue-manifest", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--max-wall-seconds", type=float, default=180)
    args = parser.parse_args()
    print(json.dumps(train(args.source_checkpoint.resolve(), args.model_manifest.resolve(),
                           args.dialogue_manifest.resolve(), args.run_name,
                           steps=args.steps, max_wall_seconds=args.max_wall_seconds), indent=2))


if __name__ == "__main__":
    main()
