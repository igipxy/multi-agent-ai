"""Two CPU arms with identical sampled rows and exact processed-token budgets."""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from .common import sha256, text_hash, write_json
from .dataset_verifier import read_split
from .student_adapter import (TinyLM, ModelConfig, answer_loss, batch, batch_at,
                              encode_rows, load_tokenizer, open_tokens, save_checkpoint,
                              set_seed, validate_checkpoint)


def sample_plan(rows: list[dict], steps: int, batch_size: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    by_level = {level: np.array([i for i, row in enumerate(rows) if row["level"] == level])
                for level in (1, 2, 3, 4)}
    if any(not len(indices) for indices in by_level.values()):
        raise ValueError("Every curriculum level requires examples")
    plan = []
    for step in range(steps):
        weights = ([0.50, 0.25, 0.15, 0.10] if step < steps // 4 else
                   [0.25, 0.35, 0.25, 0.15] if step < steps // 2 else
                   [0.20, 0.30, 0.30, 0.20])
        indices = [int(rng.choice(by_level[int(rng.choice([1, 2, 3, 4], p=weights))]))
                   for _ in range(batch_size)]
        plan.append(indices)
    return plan


def train(*, source: Path, foundation: Path, dataset: Path, run_dir: Path,
          arm: str, steps: int, seed: int = 606, batch_size: int = 16,
          lr: float = 0.0003, max_seconds: float = 600,
          teacher_rows: list[dict] | None = None,
          sampling_plan: list[list[int]] | None = None,
          prose_examples: int | None = None,
          identity_version: str = "v06") -> dict:
    if arm not in {"task_only", "task_prose"} or not 1 <= steps <= 1000 or batch_size != 16:
        raise ValueError("Unreviewed v0.6 training arm or size")
    if not 0 < max_seconds < 900 or not 0 < lr <= 0.001:
        raise ValueError("Training exceeds approved bounds")
    if identity_version not in {"v06", "v07"}:
        raise ValueError("Unknown experiment version")
    if prose_examples is None:
        prose_examples = 0 if arm == "task_only" else 4
    if not 0 <= prose_examples <= 4 or (arm == "task_only") != (prose_examples == 0):
        raise ValueError("Invalid task/prose example mix")
    if run_dir.exists():
        raise FileExistsError(run_dir)
    if shutil.disk_usage(run_dir.parent).free < 512 * 1024 * 1024:
        raise RuntimeError("Less than 512 MiB free for checkpoints")
    validated = validate_checkpoint(source, foundation)
    config: ModelConfig = validated["config"]
    manifest = validated["manifest"]
    tokenizer = load_tokenizer(foundation.parent / manifest["tokenizer_path"],
                               config.vocab_size, manifest["tokenizer_sha256"])
    rows = read_split(dataset, "train") + list(teacher_rows or [])
    validation = read_split(dataset, "validation")
    encoded = encode_rows(rows, tokenizer, config.context_length)
    val_encoded = encode_rows(validation, tokenizer, config.context_length)
    plan = sampling_plan if sampling_plan is not None else sample_plan(rows, steps, batch_size, seed)
    if len(plan) != steps or any(len(indices) != batch_size or any(i < 0 or i >= len(rows) for i in indices)
                                 for indices in plan):
        raise ValueError("Sampling plan does not match bounded training rows")
    plan_hash = text_hash(json.dumps(plan))
    set_seed(seed, 8)
    rng = np.random.default_rng(seed + 20000)
    model = TinyLM(config).cpu()
    model.load_state_dict(validated["state"]["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda index:
        min(1., (index + 1) / max(1, min(10, steps // 10))) *
        (0.1 + 0.9 * (1 + math.cos(math.pi * min(index, steps) / steps)) / 2))
    prose_stream = open_tokens(foundation, manifest, "train") if arm == "task_prose" else None
    identity = {**validated["state"]["dataset_identity"], f"{identity_version}_dataset_sha256": sha256(dataset / "manifest.json"),
                f"{identity_version}_teacher_rows_sha256": text_hash(json.dumps(teacher_rows or [], sort_keys=True)),
                f"{identity_version}_plan_sha256": plan_hash, f"{identity_version}_arm": arm}
    settings = {"arm": arm, "steps": steps, "batch_size": batch_size, "lr": lr,
                "seed": seed, "threads": 8, "max_seconds": max_seconds,
                "prose_fraction_target": prose_examples / batch_size,
                "prose_examples_per_step": prose_examples,
                "prose_loss_weight": 0.25, "sampling_plan_sha256": plan_hash,
                "optimizer_reset": True, "source_sha256": sha256(source)}
    checkpoint_config = {"model": validated["state"]["config"]["model"], f"evolution_{identity_version}": settings}
    run_dir.mkdir(parents=True)
    write_json(run_dir / "settings.json", settings)
    start = time.perf_counter()
    peak = psutil.Process().memory_info().rss
    task_tokens = prose_tokens = supervised = 0
    completed = 0
    curve = []
    status = "complete"
    with (run_dir / "train.jsonl").open("w", encoding="utf-8") as log:
        for step, indexes in enumerate(plan, 1):
            if time.perf_counter() - start >= max_seconds:
                status = "time_cap"
                break
            full_count = sum(len(encoded[index][0]) for index in indexes)
            selected = indexes[:batch_size - prose_examples]
            selected_count = sum(len(encoded[index][0]) for index in selected)
            x, y = batch(encoded, np.array(selected))
            optimizer.zero_grad(set_to_none=True)
            model.train()
            _, loss_task = model(x, y)
            loss = loss_task
            prose_count = full_count - selected_count
            if arm == "task_prose":
                remaining = prose_count
                weighted_prose = 0.
                while remaining:
                    length = min(remaining, config.context_length)
                    offset = int(rng.integers(0, len(prose_stream) - length - 1))
                    px, py = batch_at(prose_stream, np.array([offset]), length)
                    _, chunk_loss = model(px, py)
                    weighted_prose = weighted_prose + chunk_loss * length / prose_count
                    remaining -= length
                loss = loss_task + 0.25 * weighted_prose
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            task_tokens += selected_count
            prose_tokens += prose_count if arm == "task_prose" else 0
            supervised += int((y != -100).sum())
            completed = step
            peak = max(peak, psutil.Process().memory_info().rss)
            if peak > 2 * 1024**3:
                raise MemoryError("v0.6 process RSS exceeded 2 GiB")
            if step in (1, 5) or step % 40 == 0 or step == steps:
                entry = {"step": step, "train_answer_loss": float(loss_task.detach()),
                         "validation_answer_loss": answer_loss(model, val_encoded),
                         "processed_tokens": task_tokens + prose_tokens,
                         "task_tokens": task_tokens, "prose_tokens": prose_tokens,
                         "supervised_answer_tokens": supervised,
                         "elapsed_seconds": time.perf_counter() - start, "peak_rss_bytes": peak}
                curve.append(entry)
                log.write(json.dumps(entry) + "\n")
                log.flush()
                print(json.dumps({"arm": arm, **entry}), flush=True)
            if step % 120 == 0 or step == steps:
                save_checkpoint(run_dir, step, model, optimizer, scheduler,
                                checkpoint_config, identity, rng)
    if completed < 1:
        raise RuntimeError("No optimizer step completed")
    if not (run_dir / f"step_{completed:06d}.pt").exists():
        save_checkpoint(run_dir, completed, model, optimizer, scheduler,
                        checkpoint_config, identity, rng)
    checkpoint = run_dir / f"step_{completed:06d}.pt"
    elapsed = time.perf_counter() - start
    result = {"status": status, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
              "checkpoint_bytes": checkpoint.stat().st_size, "steps": completed,
              "duration_seconds": elapsed, "processed_tokens": task_tokens + prose_tokens,
              "task_tokens": task_tokens, "prose_tokens": prose_tokens,
              "supervised_answer_tokens": supervised,
              "tokens_per_second": (task_tokens + prose_tokens) / elapsed,
              "peak_rss_bytes": peak, "plan_sha256": plan_hash,
              "dataset_sha256": sha256(dataset / "manifest.json"), "settings": settings, "curve": curve}
    write_json(run_dir / "summary.json", result)
    return result
