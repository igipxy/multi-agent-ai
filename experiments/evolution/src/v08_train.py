"""Two CPU arms with identical paired supervision and prose replay."""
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
from .student_adapter import (TinyLM, answer_loss, batch, batch_at, encode_rows,
                              load_tokenizer, open_tokens, save_checkpoint, set_seed,
                              validate_checkpoint)
from .v08_contrast import contrastive_loss, sequence_log_probability
from .v08_sampler import verify_batch


def negative_rows(rows: list[dict]) -> dict[int, dict]:
    groups = {}
    for index, row in enumerate(rows):
        if row["question_pair_id"]:
            groups.setdefault(row["question_pair_id"], []).append(index)
    result = {}
    for pair in groups.values():
        if len(pair) != 2 or rows[pair[0]]["answer"] == rows[pair[1]]["answer"]:
            raise ValueError("Negative answer requires a valid distinct-answer pair")
        for left, right in (pair, pair[::-1]):
            result[left] = {**rows[left], "answer": rows[right]["answer"]}
    return result


def train(*, source: Path, foundation: Path, dataset: Path, run_dir: Path,
          plan: list[dict], steps: int, seed: int, contrast_weight: float,
          lr: float = 0.0003, max_seconds: float = 600,
          prose_ratio: float = 0.25) -> dict:
    if run_dir.exists():
        raise FileExistsError(run_dir)
    if not 1 <= steps <= 1000 or len(plan) != steps or not 0 < max_seconds < 900 or \
            not 0 < lr <= .001 or prose_ratio != .25 or not 0 <= contrast_weight <= 2:
        raise ValueError("Training exceeds reviewed v0.8 configuration")
    if shutil.disk_usage(run_dir.parent).free < 512 * 1024**2:
        raise RuntimeError("Less than 512 MiB free for checkpoint")
    checked = validate_checkpoint(source, foundation)
    config, manifest = checked["config"], checked["manifest"]
    tokenizer = load_tokenizer(foundation.parent / manifest["tokenizer_path"],
                               config.vocab_size, manifest["tokenizer_sha256"])
    rows, val_rows = read_split(dataset, "train"), read_split(dataset, "validation")
    for item in plan:
        verify_batch(rows, item)
    encoded = encode_rows(rows, tokenizer, config.context_length)
    negatives = {index: encode_rows([row], tokenizer, config.context_length)[0]
                 for index, row in negative_rows(rows).items()}
    validation = encode_rows(val_rows, tokenizer, config.context_length)
    plan_hash = text_hash(json.dumps(plan))
    set_seed(seed, 8)
    rng = np.random.default_rng(seed + 10000)
    model = TinyLM(config).cpu()
    model.load_state_dict(checked["state"]["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step:
        min(1., (step + 1) / max(1, min(10, steps // 10))) *
        (.1 + .9 * (1 + math.cos(math.pi * min(step, steps) / steps)) / 2))
    stream = open_tokens(foundation, manifest, "train")
    identity = {**checked["state"]["dataset_identity"], "v08_dataset_sha256": sha256(dataset / "pair_manifest.json"),
                "v08_plan_sha256": plan_hash, "v08_contrast_weight": contrast_weight}
    settings = {"steps": steps, "seed": seed, "threads": 8, "lr": lr, "max_seconds": max_seconds,
                "prose_ratio": prose_ratio, "prose_loss_weight": .25,
                "contrast_weight": contrast_weight, "contrast_temperature": 1.0,
                "plan_sha256": plan_hash, "source_sha256": sha256(source), "optimizer_reset": True}
    checkpoint_config = {"model": checked["state"]["config"]["model"], "evolution_v08": settings}
    run_dir.mkdir(parents=True)
    write_json(run_dir / "settings.json", settings)
    started = time.perf_counter()
    peak = psutil.Process().memory_info().rss
    task_tokens = prose_tokens = supervised = negative_tokens = 0
    complete_pairs = 0
    completed = 0
    curve = []
    status = "complete"
    with (run_dir / "train.jsonl").open("w", encoding="utf-8") as log:
        try:
            for step, item in enumerate(plan, 1):
                if time.perf_counter() - started >= max_seconds:
                    status = "time_cap"
                    break
                indexes = item["indexes"]
                x, y = batch(encoded, np.array(indexes))
                model.train()
                optimizer.zero_grad(set_to_none=True)
                logits, ce = model(x, y)
                if not torch.isfinite(ce):
                    raise FloatingPointError(f"Nonfinite answer loss at step {step}")
                loss = ce
                contrast_value = margin_value = 0.
                if contrast_weight:
                    negative_x, negative_y = batch([negatives[index] for index in indexes[:12]],
                                                   np.arange(12))
                    negative_logits, _ = model(negative_x)
                    positive = sequence_log_probability(logits[:12], y[:12])
                    negative = sequence_log_probability(negative_logits, negative_y)
                    auxiliary, margin = contrastive_loss(positive, negative, weight=contrast_weight)
                    loss = loss + auxiliary
                    contrast_value = float(auxiliary.detach())
                    margin_value = float(margin.detach().mean())
                    negative_tokens += int(sum(len(negatives[index][0]) for index in indexes[:12]))
                task_count = int(sum(len(encoded[index][0]) for index in indexes))
                # 25% of total processed input is prose. The same RNG/offsets
                # are used for A and B; no task member is removed.
                prose_count = max(1, round(task_count * prose_ratio / (1 - prose_ratio)))
                remaining = prose_count
                weighted_prose = 0.
                while remaining:
                    length = min(remaining, config.context_length)
                    offset = int(rng.integers(0, len(stream) - length - 1))
                    px, py = batch_at(stream, np.array([offset]), length)
                    _, prose_loss = model(px, py)
                    weighted_prose = weighted_prose + prose_loss * length / prose_count
                    remaining -= length
                loss = loss + .25 * weighted_prose
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite total loss at step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                scheduler.step()
                task_tokens += task_count
                prose_tokens += prose_count
                supervised += int((y != -100).sum())
                complete_pairs += 6
                completed = step
                peak = max(peak, psutil.Process().memory_info().rss)
                if peak > 2 * 1024**3:
                    raise MemoryError("v0.8 process RSS exceeded 2 GiB")
                if step in (1, 5) or step % 40 == 0 or step == steps:
                    entry = {"step": step, "train_answer_loss": float(ce.detach()),
                             "train_contrast_loss": contrast_value, "train_mean_margin": margin_value,
                             "validation_answer_loss": answer_loss(model, validation),
                             "task_tokens": task_tokens, "prose_tokens": prose_tokens,
                             "negative_scoring_tokens": negative_tokens,
                             "supervised_answer_tokens": supervised,
                             "complete_pairs": complete_pairs,
                             "elapsed_seconds": time.perf_counter() - started,
                             "peak_rss_bytes": peak}
                    curve.append(entry)
                    log.write(json.dumps(entry) + "\n")
                    log.flush()
                    print(json.dumps({"arm": run_dir.name, **entry}), flush=True)
                if step % 120 == 0 or step == steps:
                    save_checkpoint(run_dir, step, model, optimizer, scheduler,
                                    checkpoint_config, identity, rng)
        except KeyboardInterrupt:
            status = "cancelled"
            if completed:
                save_checkpoint(run_dir, completed, model, optimizer, scheduler,
                                checkpoint_config, identity, rng)
            raise
    if not completed:
        raise RuntimeError("No optimizer step completed")
    checkpoint = run_dir / f"step_{completed:06d}.pt"
    if not checkpoint.exists():
        save_checkpoint(run_dir, completed, model, optimizer, scheduler,
                        checkpoint_config, identity, rng)
    duration = time.perf_counter() - started
    result = {"status": status, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
              "checkpoint_bytes": checkpoint.stat().st_size, "steps": completed,
              "duration_seconds": duration, "task_tokens": task_tokens, "prose_tokens": prose_tokens,
              "processed_tokens": task_tokens + prose_tokens,
              "negative_scoring_tokens": negative_tokens,
              "supervised_answer_tokens": supervised, "complete_pairs": complete_pairs,
              "unique_pair_groups": len({tuple(pair) for item in plan[:completed] for pair in item["pair_indices"]}),
              "pair_completeness": 1.0, "tokens_per_second": (task_tokens + prose_tokens) / duration,
              "peak_rss_bytes": peak, "plan_sha256": plan_hash, "settings": settings, "curve": curve}
    write_json(run_dir / "summary.json", result)
    return result
