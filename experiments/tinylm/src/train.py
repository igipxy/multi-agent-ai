"""Bounded CPU-only TinyLM training with validation, resume, and atomic checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import psutil
import torch

from .checkpoint import load_checkpoint, restore_rng, save_checkpoint
from .config import load_config
from .data import batch_at, evaluate_loss, load_manifest, open_tokens, random_batch
from .model import TinyLM
from .tokenizer import file_sha256
from .utils import ROOT, atomic_json, set_seed


def lr_multiplier(step_index: int, max_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if warmup_steps and step_index < warmup_steps:
        return (step_index + 1) / warmup_steps
    progress = (step_index - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def process_peak_bytes() -> int:
    info = psutil.Process().memory_info()
    return int(getattr(info, "peak_wset", info.rss))


def train(config_path: Path, manifest_path: Path, *, run_name: str | None = None,
          resume: Path | None = None, stop_step: int | None = None,
          max_wall_seconds: float = 600, overfit_batch: bool = False,
          stop_loss: float | None = None, init_checkpoint: Path | None = None,
          sampling: str = "random") -> dict:
    if max_wall_seconds <= 0 or max_wall_seconds > 900:
        raise ValueError("This development command is capped at 900 seconds")
    if resume and init_checkpoint:
        raise ValueError("--resume and --init-checkpoint are mutually exclusive")
    if sampling not in {"random", "one_pass"} or (overfit_batch and sampling == "one_pass"):
        raise ValueError("Sampling must be random or one_pass; overfit is incompatible with one_pass")
    name, model_config, training = load_config(config_path)
    config = {"name": name, "model": asdict(model_config), "training": asdict(training),
              "overfit_batch": overfit_batch}
    if sampling != "random":
        config["sampling"] = sampling
    manifest = load_manifest(manifest_path, model_config.vocab_size)
    identity = {"manifest_sha256": file_sha256(manifest_path),
                "tokenizer_sha256": manifest["tokenizer_sha256"],
                "packed_sha256": {key: value["sha256"] for key, value in manifest["packed"].items()}}
    if resume:
        run_dir = resume.resolve().parent
    else:
        if not run_name or any(char in run_name for char in ("/", "\\", ":", "..")):
            raise ValueError("A new run needs a safe --run-name")
        run_dir = ROOT / "results" / "runs" / run_name
        run_dir.mkdir(parents=True, exist_ok=False)
    set_seed(training.seed, training.threads)
    sampling_rng = np.random.default_rng(training.seed)
    init_start = time.perf_counter()
    model = TinyLM(model_config).cpu()
    initialization_seconds = time.perf_counter() - init_start
    lineage = None
    if init_checkpoint:
        source = load_checkpoint(init_checkpoint)
        if source["config"]["model"] != config["model"]:
            raise ValueError("Initial checkpoint architecture differs from this configuration")
        if source["dataset_identity"]["tokenizer_sha256"] != identity["tokenizer_sha256"]:
            raise ValueError("Initial checkpoint tokenizer differs from this dataset")
        model.load_state_dict(source["model"], strict=True)
        lineage = {"checkpoint": str(init_checkpoint.resolve()),
                   "sha256": file_sha256(init_checkpoint), "source_step": source["step"],
                   "optimizer_reset": True}
    if lineage:
        config["initialized_from"] = lineage
    optimizer = torch.optim.AdamW(model.parameters(), lr=training.learning_rate, foreach=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda index: lr_multiplier(index, training.max_steps,
                                               training.warmup_steps, training.min_lr_ratio))
    first_step = 0
    if resume:
        state = load_checkpoint(resume, config=config, dataset_identity=identity)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng"], sampling_rng)
        first_step = int(state["step"])
    train_tokens = open_tokens(manifest_path, manifest, "train")
    val_tokens = open_tokens(manifest_path, manifest, "validation")
    context = model_config.context_length
    if min(len(train_tokens), len(val_tokens)) <= context:
        raise ValueError("Packed training/validation streams must exceed model context")
    ordered_starts = None
    if sampling == "one_pass":
        ordered_starts = np.arange(0, len(train_tokens) - context, context, dtype=np.int64)
        np.random.default_rng(training.seed).shuffle(ordered_starts)
        available_steps = len(ordered_starts) // (training.batch_size * training.gradient_accumulation)
        if available_steps < 1:
            raise ValueError("Training split is too small for one full one-pass optimizer step")
    fixed_x, fixed_y = batch_at(train_tokens, np.zeros(training.batch_size, dtype=np.int64), context)
    with torch.no_grad():
        _, initial_loss_tensor = model(fixed_x, fixed_y)
        initial_fixed_batch_loss = float(initial_loss_tensor.item())
    target_step = min(stop_step or training.max_steps, training.max_steps)
    if ordered_starts is not None:
        target_step = min(target_step, available_steps)
    if target_step <= first_step:
        raise ValueError("Requested stop step must be after the checkpoint step")
    started = time.perf_counter()
    total_tokens, last_loss, last_val = 0, None, None
    log_path = run_dir / "train.jsonl"
    with log_path.open("a", encoding="utf-8") as log:
        for step in range(first_step + 1, target_step + 1):
            if time.perf_counter() - started >= max_wall_seconds:
                break
            step_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for micro in range(training.gradient_accumulation):
                if overfit_batch:
                    x, y = fixed_x, fixed_y
                elif ordered_starts is not None:
                    offset = ((step - 1) * training.gradient_accumulation + micro) * training.batch_size
                    x, y = batch_at(train_tokens, ordered_starts[offset:offset + training.batch_size], context)
                else:
                    x, y = random_batch(train_tokens, training.batch_size, context, sampling_rng)
                _, loss = model(x, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at optimizer step {step}")
                (loss / training.gradient_accumulation).backward()
                losses.append(float(loss.item()))
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), training.grad_clip,
                                                   error_if_nonfinite=True)
            if not torch.isfinite(norm):
                raise FloatingPointError(f"Nonfinite gradient norm at optimizer step {step}")
            optimizer.step()
            scheduler.step()
            last_loss = sum(losses) / len(losses)
            elapsed = time.perf_counter() - step_start
            tokens = training.batch_size * context * training.gradient_accumulation
            total_tokens += tokens
            if step % training.eval_interval == 0 or step == target_step:
                last_val, _ = evaluate_loss(model, val_tokens, context,
                                            training.batch_size, max_batches=4)
            row = {"step": step, "train_loss": last_loss, "validation_loss": last_val,
                   "learning_rate_next": scheduler.get_last_lr()[0],
                   "grad_norm_before_clip": float(norm.item()), "step_seconds": elapsed,
                   "tokens_this_step": tokens, "training_tokens_per_second": tokens / elapsed,
                   "peak_process_ram_bytes": process_peak_bytes()}
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            print(f"step={step} loss={last_loss:.4f} val={last_val if last_val is not None else '-'} "
                  f"tok/s={tokens / elapsed:.0f}", flush=True) if step == 1 or step % 10 == 0 else None
            if step % training.save_interval == 0:
                save_checkpoint(run_dir, step, model, optimizer, scheduler,
                                config, identity, sampling_rng)
            if stop_loss is not None and last_loss <= stop_loss:
                break
    completed = step if last_loss is not None else first_step
    final_path = run_dir / f"step_{completed:06d}.pt"
    if last_loss is not None and not final_path.exists():
        save_checkpoint(run_dir, completed, model, optimizer, scheduler,
                        config, identity, sampling_rng)
    if last_loss is None:
        raise TimeoutError("Time budget ended before one training step")
    with torch.no_grad():
        _, final_fixed_loss_tensor = model(fixed_x, fixed_y)
        final_fixed_batch_loss = float(final_fixed_loss_tensor.item())
    wall = time.perf_counter() - started
    summary = {"name": name, "run_dir": str(run_dir.resolve()),
               "checkpoint": str(final_path.resolve()), "started_step": first_step,
               "completed_step": completed, "overfit_batch": overfit_batch,
               "initial_fixed_batch_loss": initial_fixed_batch_loss,
               "final_fixed_batch_loss": final_fixed_batch_loss,
               "last_training_loss": last_loss, "last_validation_loss": last_val,
               "training_wall_seconds": wall, "training_tokens": total_tokens,
               "training_tokens_per_second": total_tokens / wall,
               "model_initialization_seconds": initialization_seconds,
               "parameter_count": model.parameter_count,
               "peak_process_ram_bytes": process_peak_bytes(),
               "checkpoint_bytes": final_path.stat().st_size,
               "dataset_identity": identity, "initialized_from": lineage,
               "sampling": sampling, "unique_train_stream_tokens": len(train_tokens),
               "one_pass_nonoverlapping_windows": ordered_starts is not None}
    current_summary = run_dir / "summary.json"
    if current_summary.exists():
        previous = run_dir / f"summary_step_{first_step:06d}.json"
        if previous.exists():
            raise FileExistsError(f"Refusing to overwrite earlier run summary: {previous}")
        shutil.copy2(current_summary, previous)
    atomic_json(current_summary, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "tiny_1m.yaml")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-name", help="New versioned run directory name")
    parser.add_argument("--resume", type=Path, help="Local checkpoint file to continue")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="Load compatible model weights into a fresh run and optimizer")
    parser.add_argument("--stop-step", type=int, help="Stop at this total optimizer step")
    parser.add_argument("--max-wall-seconds", type=float, default=600)
    parser.add_argument("--overfit-batch", action="store_true")
    parser.add_argument("--stop-loss", type=float)
    parser.add_argument("--sampling", choices=("random", "one_pass"), default="random")
    args = parser.parse_args()
    result = train(args.config.resolve(), args.manifest.resolve(), run_name=args.run_name,
                   resume=args.resume, stop_step=args.stop_step,
                   max_wall_seconds=args.max_wall_seconds,
                   overfit_batch=args.overfit_batch, stop_loss=args.stop_loss,
                   init_checkpoint=args.init_checkpoint, sampling=args.sampling)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
