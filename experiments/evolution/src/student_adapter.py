"""CPU-only TinyLM adapter with strict tokenizer, dataset, and resume identity."""
from __future__ import annotations

import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from .common import LAB, TINY, sha256, write_json
from .dataset_verifier import read_split

sys.path.insert(0, str(LAB / "experiments"))
from tinylm.src.checkpoint import load_checkpoint, restore_rng, save_checkpoint  # noqa: E402
from tinylm.src.config import ModelConfig  # noqa: E402
from tinylm.src.data import batch_at, evaluate_loss, load_manifest, open_tokens  # noqa: E402
from tinylm.src.generate import load_trained  # noqa: E402
from tinylm.src.model import TinyLM  # noqa: E402
from tinylm.src.tokenizer import load_tokenizer  # noqa: E402
from tinylm.src.train_context_v04 import answer_loss, batch, encode_rows  # noqa: E402
from tinylm.src.utils import set_seed  # noqa: E402


def validate_checkpoint(checkpoint: Path, foundation_manifest: Path) -> dict:
    state = load_checkpoint(checkpoint)
    config = ModelConfig(**state["config"]["model"])
    manifest = load_manifest(foundation_manifest, config.vocab_size)
    identity = state["dataset_identity"]
    if identity["manifest_sha256"] != sha256(foundation_manifest):
        raise ValueError("Foundation manifest does not match student checkpoint")
    if identity["tokenizer_sha256"] != manifest["tokenizer_sha256"]:
        raise ValueError("Tokenizer hash does not match student checkpoint")
    return {"config": config, "state": state, "manifest": manifest}


def prepare_rows(folder: Path, teacher_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    train = read_split(folder, "train") + teacher_rows
    validation = read_split(folder, "validation")
    return train, validation


def train(*, baseline: Path, foundation_manifest: Path, dataset_dir: Path,
          teacher_rows: list[dict], run_dir: Path, settings: dict,
          resume: Path | None = None) -> dict:
    if run_dir.exists() and resume is None:
        raise FileExistsError(run_dir)
    if not 1 <= int(settings["steps"]) <= 1000 or not 1 <= int(settings["batch_size"]) <= 32:
        raise ValueError("Training steps/batch exceed reviewed bounds")
    if not 1 <= int(settings["threads"]) <= 8 or not 0 <= float(settings["general_prose_fraction"]) <= 0.25:
        raise ValueError("Threads or prose fraction exceed reviewed bounds")
    if not 0 < float(settings["learning_rate"]) <= 0.001 or not 0 < float(settings["max_training_seconds"]) <= 840:
        raise ValueError("Learning rate or wall time exceed reviewed bounds")
    if shutil.disk_usage(run_dir.parent).free < 2 * int(settings["max_disk_bytes"]):
        raise RuntimeError("Insufficient free disk for bounded checkpoint and logs")
    validated = validate_checkpoint(baseline, foundation_manifest)
    config: ModelConfig = validated["config"]
    manifest = validated["manifest"]
    tokenizer = load_tokenizer(foundation_manifest.parent / manifest["tokenizer_path"],
                               config.vocab_size, manifest["tokenizer_sha256"])
    train_rows, val_rows = prepare_rows(dataset_dir, teacher_rows)
    encoded = encode_rows(train_rows, tokenizer, config.context_length)
    validation = encode_rows(val_rows, tokenizer, config.context_length)
    set_seed(int(settings["seed"]), int(settings["threads"]))
    model = TinyLM(config).cpu()
    model.load_state_dict(validated["state"]["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings["learning_rate"]), weight_decay=0.01)
    steps = int(settings["steps"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step:
        min(1.0, (step + 1) / max(1, min(10, steps // 10)))
        * (0.1 + 0.9 * (1 + math.cos(math.pi * min(step, steps) / steps)) / 2))
    dataset_hash = sha256(dataset_dir / "manifest.json")
    teacher_hash = sha256(run_dir.parent / "teacher_accepted.json") if (run_dir.parent / "teacher_accepted.json").exists() else None
    identity = dict(validated["state"]["dataset_identity"])
    identity.update({"evolution_dataset_sha256": dataset_hash,
                     "evolution_teacher_sha256": teacher_hash})
    train_config = {"model": validated["state"]["config"]["model"],
                    "evolution": dict(settings), "baseline_sha256": sha256(baseline)}
    rng = np.random.default_rng(int(settings["seed"]))
    start_step = 0
    processed = answer_tokens = general_tokens = 0
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.jsonl"
    if resume:
        saved = load_checkpoint(resume, config=train_config, dataset_identity=identity)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        restore_rng(saved["rng"], rng)
        start_step = int(saved["step"])
        if not log_path.exists():
            raise ValueError("Resume log is missing")
        history = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        matching = [row for row in history if row["step"] == start_step]
        if not matching:
            raise ValueError("Resume checkpoint step is absent from log")
        processed, answer_tokens, general_tokens = (matching[-1][key] for key in
            ("processed_tokens", "answer_tokens", "general_tokens"))
    general_stream = open_tokens(foundation_manifest, manifest, "train")
    begun = time.perf_counter()
    peak = psutil.Process().memory_info().rss
    curve = []
    completed = start_step
    last_saved = start_step
    status = "complete"
    with log_path.open("a" if resume else "w", encoding="utf-8") as handle:
        try:
            for step in range(start_step + 1, steps + 1):
                if time.perf_counter() - begun >= float(settings["max_training_seconds"]):
                    status = "time_cap"
                    break
                indices = rng.integers(0, len(encoded), size=int(settings["batch_size"]))
                x, y = batch(encoded, indices)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                _, task_loss = model(x, y)
                loss = task_loss
                task_count = int((x != 0).sum())
                # Add one licensed general-text window when the processed-token mix falls below target.
                mix = float(settings["general_prose_fraction"])
                use_prose = mix > 0 and general_tokens < mix * (processed + task_count)
                prose_count = 0
                if use_prose:
                    start = rng.integers(0, len(general_stream) - config.context_length)
                    gx, gy = batch_at(general_stream, np.array([start]), config.context_length)
                    _, prose_loss = model(gx, gy)
                    loss = task_loss + 0.25 * prose_loss
                    prose_count = config.context_length
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                processed += task_count + prose_count
                answer_tokens += int((y != -100).sum())
                general_tokens += prose_count
                completed = step
                peak = max(peak, psutil.Process().memory_info().rss)
                if peak > int(settings["max_peak_ram_bytes"]):
                    raise MemoryError("Training exceeded the configured process RAM cap")
                if step == 1 or step == 5 or step % 20 == 0 or step == steps:
                    row = {"step": step, "train_answer_loss": task_loss.detach().item(),
                           "validation_answer_loss": answer_loss(model, validation),
                           "processed_tokens": processed, "answer_tokens": answer_tokens,
                           "general_tokens": general_tokens,
                           "elapsed_seconds": time.perf_counter() - begun, "peak_rss_bytes": peak}
                    curve.append(row)
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                    print(json.dumps(row), flush=True)
                    if step == 5 or step % 60 == 0 or step == steps:
                        save_checkpoint(run_dir, step, model, optimizer, scheduler,
                                        train_config, identity, rng)
                        last_saved = step
        except KeyboardInterrupt:
            status = "cancelled"
        except BaseException:
            status = "failed"
            raise
        finally:
            if completed > last_saved:
                row = {"step": completed, "train_answer_loss": None,
                       "validation_answer_loss": None, "processed_tokens": processed,
                       "answer_tokens": answer_tokens, "general_tokens": general_tokens,
                       "elapsed_seconds": time.perf_counter() - begun, "peak_rss_bytes": peak}
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                save_checkpoint(run_dir, completed, model, optimizer, scheduler,
                                train_config, identity, rng)
    if completed == 0:
        raise RuntimeError(f"Training stopped before its first optimizer step ({status}); no checkpoint was produced")
    checkpoint = run_dir / f"step_{completed:06d}.pt"
    duration = time.perf_counter() - begun
    result = {"status": status, "checkpoint": str(checkpoint),
              "checkpoint_sha256": sha256(checkpoint), "baseline_sha256": sha256(baseline),
              "steps": completed, "duration_seconds": duration,
              "processed_tokens": processed, "answer_tokens": answer_tokens,
              "general_tokens": general_tokens, "prose_fraction_actual": general_tokens / processed,
              "tokens_per_second": processed / duration, "peak_rss_bytes": peak,
              "checkpoint_bytes": checkpoint.stat().st_size,
              "validation_answer_loss": answer_loss(model, validation),
              "curve": curve, "config": train_config, "dataset_identity": identity}
    write_json(run_dir / "summary.json", result)
    return result
