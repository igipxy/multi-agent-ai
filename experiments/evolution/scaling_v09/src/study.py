"""Reproducible, bounded CPU scaling probes and equal-token training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml

from experiments.tinylm.src.checkpoint import load_checkpoint, restore_rng, save_checkpoint
from experiments.tinylm.src.config import ModelConfig
from experiments.tinylm.src.data import batch_at, evaluate_loss, load_manifest, open_tokens
from experiments.tinylm.src.model import TinyLM
from experiments.tinylm.src.tokenizer import file_sha256, load_tokenizer
from experiments.tinylm.src.utils import set_seed
from experiments.evolution.src.v08_data import build as build_context, verify as verify_context

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "study.yaml"
PROCESS = psutil.Process()


def atomic_json(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def settings() -> tuple[dict, Path, dict]:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    manifest_path = (CONFIG.parent / raw["tokenizer_manifest"]).resolve()
    manifest = load_manifest(manifest_path, 8192)
    load_tokenizer(manifest_path.parent / manifest["tokenizer_path"], 8192,
                   manifest["tokenizer_sha256"])
    return raw, manifest_path, manifest


def configuration(raw: dict, name: str) -> ModelConfig:
    if name not in raw["models"]:
        raise ValueError(f"Unknown scaling model: {name}")
    model = ModelConfig(**raw["models"][name])
    if model.context_length != raw["context_length"] or model.vocab_size != 8192:
        raise ValueError("All scaling models must share tokenizer and context")
    return model


def training_flops(parameters: int, tokens: int, model: ModelConfig) -> int:
    """6PT plus an approximate 12 L d T² attention term for training."""
    if min(parameters, tokens) <= 0:
        raise ValueError("FLOP estimate needs positive size and token count")
    return 6 * parameters * tokens + 12 * model.n_layers * model.d_model * model.context_length * tokens


def resource_guard(raw: dict) -> dict:
    rss = PROCESS.memory_info().rss
    available = psutil.virtual_memory().available
    free_disk = shutil.disk_usage(ROOT).free
    if rss >= raw["process_ram_limit_gib"] * 2**30:
        raise MemoryError("Scaling process reached its 8 GiB RAM ceiling")
    if available < raw["minimum_available_ram_gib"] * 2**30:
        raise MemoryError("System has less than 2 GiB available RAM; stop before paging")
    if free_disk < raw["minimum_free_disk_gib"] * 2**30:
        raise OSError("Insufficient free disk space for a versioned checkpoint")
    return {"rss_bytes": rss, "available_system_bytes": available, "free_disk_bytes": free_disk}


def freeze() -> dict:
    raw, manifest_path, manifest = settings()
    destination = ROOT / "datasets" / "frozen.json"
    if destination.exists():
        raise FileExistsError("v0.9 evaluation is already frozen")
    context_dir = ROOT / "datasets" / "context_v09"
    build_context(context_dir, train_groups=30, validation_groups=100, test_groups=30,
                  train_seed=909, evaluation_seed=1909)
    audit = verify_context(context_dir)
    record = {"id": raw["id"], "configuration_sha256": file_sha256(CONFIG),
              "foundation_manifest_sha256": file_sha256(manifest_path),
              "tokenizer_sha256": manifest["tokenizer_sha256"],
              "packed_sha256": {name: entry["sha256"] for name, entry in manifest["packed"].items()},
              "source": manifest["source"], "license": manifest["license"],
              "source_documents": {name: entry["documents"] for name, entry in manifest["packed"].items()},
              "unique_train_tokens": manifest["packed"]["train"]["tokens"],
              "context_row_manifest_sha256": audit["rows"]["manifest_sha256"],
              "context_pair_manifest_sha256": audit["pair_manifest_sha256"],
              "validation_pairs": audit["splits"]["validation"]["count"],
              "confirmation_pairs": audit["splits"]["confirmation"]["count"],
              "confirmation_sealed": True}
    atomic_json(destination, record)
    return record


def verify_frozen() -> tuple[dict, Path, dict]:
    raw, manifest_path, manifest = settings()
    record = json.loads((ROOT / "datasets" / "frozen.json").read_text(encoding="utf-8"))
    audit = verify_context(ROOT / "datasets" / "context_v09")
    if (record["configuration_sha256"] != file_sha256(CONFIG) or
            record["foundation_manifest_sha256"] != file_sha256(manifest_path) or
            record["context_row_manifest_sha256"] != audit["rows"]["manifest_sha256"] or
            record["context_pair_manifest_sha256"] != audit["pair_manifest_sha256"]):
        raise ValueError("Frozen scaling data or configuration changed")
    return raw, manifest_path, manifest


def freeze_balanced_schedule() -> dict:
    raw, _, manifest = verify_frozen()
    path = ROOT / "datasets" / "balanced_schedule.json"
    if path.exists():
        raise FileExistsError(path)
    steps = raw["equal_token_windows"] // raw["batch_size"]
    context = raw["context_length"]
    if any(steps * context + context > manifest["packed"][f"train_{language}"]["tokens"]
           for language in ("en", "id")):
        raise ValueError("Balanced schedule exceeds one language stream")
    record = {"method": "one fresh nonoverlapping 256-token English window and one "
                        "Indonesian window per step; shared order across all model sizes",
              "steps": steps, "batch_size": 2, "context_length": context,
              "input_tokens_per_language": steps * context,
              "source_sha256": {language: manifest["packed"][f"train_{language}"]["sha256"]
                                for language in ("en", "id")},
              "frozen_manifest_sha256": file_sha256(ROOT / "datasets" / "frozen.json")}
    atomic_json(path, record)
    return record


def verify_balanced_schedule(manifest: dict) -> dict:
    path = ROOT / "datasets" / "balanced_schedule.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["frozen_manifest_sha256"] != file_sha256(ROOT / "datasets" / "frozen.json") or any(
            record["source_sha256"][language] != manifest["packed"][f"train_{language}"]["sha256"]
            for language in ("en", "id")):
        raise ValueError("Balanced schedule or corpus identity changed")
    return record


def count_models() -> dict:
    raw, _, _ = settings()
    result = {}
    for name in raw["models"]:
        start = time.perf_counter()
        model = TinyLM(configuration(raw, name))
        result[name] = {"parameters": model.parameter_count,
                        "initialization_seconds": time.perf_counter() - start,
                        "estimated_parameter_bytes_fp32": model.parameter_count * 4}
        del model
    return result


def _step(model: TinyLM, optimizer: torch.optim.Optimizer, x: torch.Tensor,
          y: torch.Tensor) -> float:
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(x, y)
    if loss is None or not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.item())


def benchmark(name: str, threads: int, *, steps: int = 4) -> dict:
    raw, manifest_path, manifest = verify_frozen()
    if threads not in raw["threads"] or steps < 3:
        raise ValueError("Unsupported thread count or insufficient warmup steps")
    torch.set_num_threads(threads)
    set_seed(raw["seed"], threads)
    resource_guard(raw)
    init_start = time.perf_counter()
    model = TinyLM(configuration(raw, name))
    init_seconds = time.perf_counter() - init_start
    optimizer = torch.optim.AdamW(model.parameters(), lr=raw["learning_rate"], foreach=False)
    stream = open_tokens(manifest_path, manifest, "train")
    batch = raw["batch_size"]
    context = raw["context_length"]
    durations = []
    peak = PROCESS.memory_info().rss
    minimum_available = psutil.virtual_memory().available
    for step in range(steps):
        starts = np.arange(step * batch * context, (step + 1) * batch * context,
                           context, dtype=np.int64)
        x, y = batch_at(stream, starts, context)
        start = time.perf_counter()
        loss = _step(model, optimizer, x, y)
        elapsed = time.perf_counter() - start
        if step:
            durations.append(elapsed)
        guard = resource_guard(raw)
        peak = max(peak, guard["rss_bytes"])
        minimum_available = min(minimum_available, guard["available_system_bytes"])
    # A short fixed prompt isolates model inference from tokenizer and GUI costs.
    model.eval()
    prompt = x[:1, :32]
    with torch.no_grad():
        model(prompt)
        start = time.perf_counter()
        generated = model.generate(prompt, 8, greedy=True)
        infer_seconds = time.perf_counter() - start
    return {"name": name, "threads": threads, "parameters": model.parameter_count,
            "warmup_steps": 1, "timed_steps": len(durations), "batch_size": batch,
            "context_length": context, "input_tokens_per_step": batch * context,
            "median_step_seconds": statistics.median(durations),
            "training_tokens_per_second": batch * context / statistics.median(durations),
            "last_loss": loss, "initialization_seconds": init_seconds,
            "peak_rss_bytes": peak, "minimum_available_system_bytes": minimum_available,
            "inference_tokens_per_second": 8 / infer_seconds,
            "inference_generated_tokens": generated.shape[1] - prompt.shape[1],
            "cpu_percent_snapshot": PROCESS.cpu_percent(interval=.05),
            "estimated_training_flops_per_step": training_flops(model.parameter_count,
                                                                batch * context, model.config)}


def overfit(name: str, threads: int, *, steps: int = 12) -> dict:
    raw, manifest_path, manifest = verify_frozen()
    torch.set_num_threads(threads)
    set_seed(raw["seed"], threads)
    model = TinyLM(configuration(raw, name))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, foreach=False)
    stream = open_tokens(manifest_path, manifest, "train")
    x, y = batch_at(stream, np.array([0], dtype=np.int64), 32)
    with torch.no_grad():
        _, value = model(x, y)
        before = float(value.item())
    losses = [_step(model, optimizer, x, y) for _ in range(steps)]
    with torch.no_grad():
        _, value = model(x, y)
        after = float(value.item())
    if not math.isfinite(after) or after >= before * .7:
        raise AssertionError(f"{name} did not overfit tiny fixture: {before:.3f} -> {after:.3f}")
    return {"name": name, "steps": steps, "initial_loss": before,
            "final_loss": after, "peak_rss_bytes": PROCESS.memory_info().rss}


def budget(probes: list[dict]) -> dict:
    raw, _, manifest = verify_frozen()
    sizes = count_models()
    windows = raw["equal_token_windows"]
    tokens = windows * raw["context_length"]
    chosen = {name: min((p for p in probes if p["name"] == name),
                        key=lambda p: p["median_step_seconds"]) for name in raw["models"]}
    base_flops = training_flops(sizes["5m"]["parameters"], 1_600_000,
                                configuration(raw, "5m"))
    proposal = {}
    for name in raw["models"]:
        cfg = configuration(raw, name)
        step_tokens = raw["batch_size"] * cfg.context_length
        equal_steps = math.ceil(tokens / step_tokens)
        equal_seconds = chosen[name]["median_step_seconds"] * equal_steps * 1.5
        matched_tokens = (base_flops // training_flops(sizes[name]["parameters"], 1, cfg)
                          // step_tokens) * step_tokens
        matched_seconds = (matched_tokens // step_tokens * chosen[name]["median_step_seconds"] * 1.5)
        proposal[name] = {"parameters": sizes[name]["parameters"],
                          "best_threads": chosen[name]["threads"],
                          "equal_tokens": tokens, "equal_token_steps": equal_steps,
                          "equal_token_conservative_seconds": equal_seconds,
                          "equal_token_flops_estimate": training_flops(sizes[name]["parameters"], tokens, cfg),
                          "matched_compute_tokens": matched_tokens,
                          "matched_compute_steps": matched_tokens // step_tokens,
                          "matched_compute_conservative_seconds": matched_seconds,
                          "matched_compute_flops_estimate": training_flops(sizes[name]["parameters"],
                                                                             matched_tokens, cfg),
                          "estimated_checkpoint_bytes": sizes[name]["parameters"] * 12}
    return {"formula": "6*parameters*tokens + 12*layers*d_model*context*tokens; rough training FLOPs",
            "timing_multiplier": 1.5, "unique_train_tokens": manifest["packed"]["train"]["tokens"],
            "equal_token_proposal": proposal, "approval_required_seconds_per_run": 900,
            "run_hard_cap_seconds": raw["max_run_seconds"]}


def _prose_losses(model: TinyLM, manifest_path: Path, manifest: dict,
                  *, split: str, context: int, batch: int) -> dict:
    model.eval()
    output = {}
    for language in ("en", "id"):
        stream = open_tokens(manifest_path, manifest, f"{split}_{language}")
        loss, count = evaluate_loss(model, stream, context, batch, max_batches=4)
        output[language] = {"loss": loss, "perplexity": math.exp(loss), "tokens": count}
    return output


def train_equal(name: str, threads: int, *, run_id: str,
                resume_checkpoint: Path | None = None,
                stop_after_step: int | None = None) -> dict:
    raw, manifest_path, manifest = verify_frozen()
    schedule = verify_balanced_schedule(manifest)
    if threads not in raw["threads"] or not run_id.startswith(raw["id"] + "-"):
        raise ValueError("Use a permitted thread count and a new versioned run ID")
    run = ROOT / "checkpoints" / run_id
    if run.exists() and resume_checkpoint is None:
        raise FileExistsError(run)
    if resume_checkpoint is not None and resume_checkpoint.parent.resolve() != run.resolve():
        raise ValueError("Resume checkpoint must belong to the specified versioned run")
    guard = resource_guard(raw)
    torch.set_num_threads(threads)
    set_seed(raw["seed"], threads)
    config = configuration(raw, name)
    model = TinyLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=raw["learning_rate"], foreach=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda index: min(1.0, (index + 1) / raw["warmup_steps"]))
    streams = {language: open_tokens(manifest_path, manifest, f"train_{language}")
               for language in ("en", "id")}
    context = raw["context_length"]
    batch = raw["batch_size"]
    windows = raw["equal_token_windows"]
    if windows % batch or batch != 2 or any(
            schedule["steps"] * context + context > len(stream)
            for stream in streams.values()):
        raise ValueError("Equal-token window budget does not fit the source corpus")
    steps = windows // batch
    if stop_after_step is not None and not 1 <= stop_after_step <= steps:
        raise ValueError("stop_after_step must be within the planned run")
    if resume_checkpoint is None:
        run.mkdir(parents=True)
    log = run / "training.jsonl"
    data_identity = {"manifest_sha256": file_sha256(manifest_path),
                     "tokenizer_sha256": manifest["tokenizer_sha256"],
                     "train_stream_sha256": manifest["packed"]["train"]["sha256"],
                     "frozen_v09_sha256": file_sha256(ROOT / "datasets" / "frozen.json"),
                     "balanced_schedule_sha256": file_sha256(ROOT / "datasets" / "balanced_schedule.json")}
    saved_config = {"name": name, "model": asdict(config), "study_config_sha256": file_sha256(CONFIG),
                    "seed": raw["seed"], "batch_size": batch, "threads": threads,
                    "learning_rate": raw["learning_rate"], "steps": steps,
                    "sampling": schedule["method"]}
    summary_path = run / "summary.json"
    previous = json.loads(summary_path.read_text(encoding="utf-8")) if resume_checkpoint and summary_path.exists() else None
    if previous and previous["status"] == "complete":
        raise ValueError("A completed run cannot be resumed")
    sampling_rng = np.random.default_rng(raw["seed"])
    first_step = 0
    if resume_checkpoint:
        state = load_checkpoint(resume_checkpoint, config=saved_config, dataset_identity=data_identity)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng"], sampling_rng)
        first_step = int(state["step"])
        if first_step >= steps:
            raise ValueError("Resume checkpoint is already at the planned end")
        if previous and previous["steps"] != first_step:
            raise ValueError("Partial summary and resume checkpoint have different steps")
        if log.exists():
            original_lines = log.read_text(encoding="utf-8").splitlines()
            retained = [line for line in original_lines if json.loads(line)["step"] <= first_step]
            if len(retained) != len(original_lines):
                backup = run / f"training_before_resume_{first_step:06d}.jsonl"
                if backup.exists():
                    raise FileExistsError(backup)
                shutil.copy2(log, backup)
                log.write_text("".join(line + "\n" for line in retained), encoding="utf-8")
    initial = previous["initial_validation"] if previous else _prose_losses(
        model, manifest_path, manifest, split="validation", context=context, batch=batch)
    started = time.perf_counter()
    peak = max(PROCESS.memory_info().rss, previous["peak_rss_bytes"] if previous else 0)
    completed = first_step
    status = "complete"
    with log.open("a" if resume_checkpoint else "w", encoding="utf-8") as handle:
        try:
            for step in range(first_step, steps):
                if time.perf_counter() - started >= raw["max_run_seconds"]:
                    status = "time_limit"
                    break
                if stop_after_step is not None and step >= stop_after_step:
                    status = "pilot_stop"
                    break
                resource_guard(raw)
                english_x, english_y = batch_at(streams["en"],
                                                 np.array([step * context], dtype=np.int64), context)
                indonesian_x, indonesian_y = batch_at(streams["id"],
                                                       np.array([step * context], dtype=np.int64), context)
                x = torch.cat((english_x, indonesian_x), dim=0)
                y = torch.cat((english_y, indonesian_y), dim=0)
                tick = time.perf_counter()
                loss = _step(model, optimizer, x, y)
                scheduler.step()
                completed = step + 1
                peak = max(peak, PROCESS.memory_info().rss)
                if completed == 1 or completed % 20 == 0 or completed == steps:
                    row = {"step": completed, "train_loss": loss,
                           "processed_tokens": completed * batch * context,
                           "step_seconds": time.perf_counter() - tick,
                           "peak_rss_bytes": peak,
                           "available_system_bytes": psutil.virtual_memory().available}
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                if completed % 50 == 0 and completed < steps:
                    save_checkpoint(run, completed, model, optimizer, scheduler,
                                    saved_config, data_identity, sampling_rng)
        except (KeyboardInterrupt, MemoryError, OSError) as error:
            status = "interrupted_" + type(error).__name__
    if completed == first_step:
        raise TimeoutError("No complete optimizer step; no checkpoint saved")
    elapsed = time.perf_counter() - started + (previous["training_seconds"] if previous else 0)
    validation = _prose_losses(model, manifest_path, manifest, split="validation", context=context, batch=batch)
    # A partial run remains a partial checkpoint; it is never eligible for selection.
    checkpoint = run / f"step_{completed:06d}.pt"
    if not checkpoint.exists():
        checkpoint = save_checkpoint(run, completed, model, optimizer, scheduler,
                                     saved_config, data_identity, sampling_rng)
    loaded = load_checkpoint(checkpoint, config=saved_config, dataset_identity=data_identity)
    assert loaded["step"] == completed
    record = {"name": name, "run_id": run_id, "status": status, "steps": completed,
              "planned_steps": steps, "parameters": model.parameter_count,
              "processed_tokens": completed * batch * context,
              "unique_training_tokens_exposed": completed * batch * context,
              "english_training_tokens": completed * context,
              "indonesian_training_tokens": completed * context,
              "training_seconds": elapsed, "tokens_per_second": completed * batch * context / elapsed,
              "peak_rss_bytes": peak, "initial_validation": initial,
              "final_validation": validation,
              "checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(checkpoint),
              "checkpoint_bytes": checkpoint.stat().st_size,
              "estimated_flops": training_flops(model.parameter_count,
                                                 completed * batch * context, config),
              "threads": threads, "start_resources": guard,
              "test_sealed": True}
    if previous:
        archive = run / f"summary_before_resume_{first_step:06d}.json"
        if archive.exists():
            raise FileExistsError(archive)
        shutil.copy2(summary_path, archive)
        summary_path.unlink()
    atomic_json(summary_path, record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "freeze-schedule", "count", "benchmark", "overfit", "train-equal"))
    parser.add_argument("--model", choices=("5m", "20m", "50m"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--run-id")
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--stop-after-step", type=int)
    args = parser.parse_args()
    if args.action == "freeze":
        result = freeze()
    elif args.action == "freeze-schedule":
        result = freeze_balanced_schedule()
    elif args.action == "count":
        result = count_models()
    elif args.action == "benchmark":
        if args.model is None:
            parser.error("--model is required")
        result = benchmark(args.model, args.threads)
    elif args.action == "overfit":
        if args.model is None:
            parser.error("--model is required")
        result = overfit(args.model, args.threads)
    else:
        if not args.model or not args.run_id:
            parser.error("--model and --run-id are required")
        result = train_equal(args.model, args.threads, run_id=args.run_id,
                             resume_checkpoint=args.resume_checkpoint,
                             stop_after_step=args.stop_after_step)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
