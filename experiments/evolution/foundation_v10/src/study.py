"""Bounded, reproducible CPU scaling checks on the v0.10 train-only tokenizer."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml

from experiments.evolution.src.v08_data import build as build_context, verify as verify_context
from experiments.evolution.scaling_v09.src.study import training_flops
from experiments.tinylm.src.checkpoint import load_checkpoint, restore_rng, save_checkpoint
from experiments.tinylm.src.config import ModelConfig
from experiments.tinylm.src.data import batch_at, evaluate_loss, open_tokens
from experiments.tinylm.src.model import TinyLM
from experiments.tinylm.src.tokenizer import file_sha256, load_tokenizer
from experiments.tinylm.src.utils import set_seed
from .corpus import ROOT, verify as verify_corpus

CONFIG = ROOT / "configs/study.yaml"
CORPUS = ROOT / "datasets/local-a/manifest.json"
FROZEN = ROOT / "datasets/frozen.json"
PROCESS = psutil.Process()


def settings() -> tuple[dict, dict]:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    manifest = verify_corpus(CORPUS)
    if manifest["vocab_size"] != 8192:
        raise ValueError("v0.10 study requires 8192-token corpus")
    return raw, manifest


def configuration(raw: dict, name: str) -> ModelConfig:
    config = ModelConfig(**raw["models"][name])
    if config.vocab_size != 8192 or config.context_length != raw["context_length"]:
        raise ValueError("Scaling models must share tokenizer and context")
    return config


def guard(raw: dict) -> dict:
    rss = PROCESS.memory_info().rss
    available = psutil.virtual_memory().available
    disk = shutil.disk_usage(ROOT).free
    if rss > raw["process_ram_limit_gib"] * 2**30:
        raise MemoryError("Process RAM limit exceeded")
    if available < raw["minimum_available_ram_gib"] * 2**30:
        raise MemoryError("Insufficient free system RAM")
    if disk < raw["minimum_free_disk_gib"] * 2**30:
        raise OSError("Insufficient free disk")
    return {"rss_bytes": rss, "available_system_bytes": available, "free_disk_bytes": disk}


def freeze() -> dict:
    raw, manifest = settings()
    if FROZEN.exists():
        raise FileExistsError(FROZEN)
    context = ROOT / "datasets/context_v10"
    if not context.exists():
        build_context(context, train_groups=24, validation_groups=100, test_groups=40,
                      train_seed=1010, evaluation_seed=2010)
    audit = verify_context(context)
    record = {"id": raw["id"], "study_config_sha256": file_sha256(CONFIG),
              "corpus_manifest_sha256": file_sha256(CORPUS),
              "tokenizer_sha256": manifest["tokenizer_sha256"],
              "prose_validation_sha256": {lang: manifest["packed"][f"validation_{lang}"]["sha256"]
                                           for lang in ("en", "id")},
              "prose_test_sha256": {lang: manifest["packed"][f"test_{lang}"]["sha256"]
                                     for lang in ("en", "id")},
              "context_rows_manifest_sha256": audit["rows"]["manifest_sha256"],
              "context_pairs_manifest_sha256": audit["pair_manifest_sha256"],
              "confirmation_sealed": True,
              "selection_policy": "Validation only: prefer lower mean bilingual held-out loss; require each language not worse than 5M by more than 0.05 for larger-model practical recommendation; contextual accuracy, RAM and speed are independent costs. Open test once after selection. No desktop promotion."}
    FROZEN.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def verify_frozen() -> tuple[dict, dict, dict]:
    raw, manifest = settings()
    record = json.loads(FROZEN.read_text(encoding="utf-8"))
    audit = verify_context(ROOT / "datasets/context_v10")
    if (record["study_config_sha256"] != file_sha256(CONFIG) or
            record["corpus_manifest_sha256"] != file_sha256(CORPUS) or
            record["tokenizer_sha256"] != manifest["tokenizer_sha256"] or
            record["context_rows_manifest_sha256"] != audit["rows"]["manifest_sha256"] or
            record["context_pairs_manifest_sha256"] != audit["pair_manifest_sha256"]):
        raise ValueError("Frozen v0.10 protocol changed")
    return raw, manifest, record


def models() -> dict:
    raw, _ = settings()
    output = {}
    for name in raw["models"]:
        start = time.perf_counter()
        model = TinyLM(configuration(raw, name))
        output[name] = {"parameters": model.parameter_count,
                        "initialization_seconds": time.perf_counter() - start}
        del model
    return output


def _step(model: TinyLM, optimizer: torch.optim.Optimizer,
          x: torch.Tensor, y: torch.Tensor) -> float:
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(x, y)
    if loss is None or not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.item())


def _batch(streams: dict, step: int, context: int) -> tuple[torch.Tensor, torch.Tensor]:
    parts = [batch_at(streams[lang], np.array([step * context], dtype=np.int64), context)
             for lang in ("en", "id")]
    return torch.cat([part[0] for part in parts]), torch.cat([part[1] for part in parts])


def _losses(model: TinyLM, manifest: dict, split: str) -> dict:
    result = {}
    for language in ("en", "id"):
        loss, tokens = evaluate_loss(model, open_tokens(CORPUS, manifest, f"{split}_{language}"),
                                     256, 2, max_batches=4)
        result[language] = {"loss": loss, "perplexity": math.exp(loss), "tokens": tokens}
    return result


def benchmark(name: str, threads: int, steps: int = 4, *,
              corpus_path: Path | None = None, config_path: Path | None = None) -> dict:
    if corpus_path is None and config_path is None:
        raw, manifest, _ = verify_frozen()
        source = CORPUS
    else:
        source = corpus_path or CORPUS
        raw = yaml.safe_load((config_path or CONFIG).read_text(encoding="utf-8"))
        manifest = verify_corpus(source)
    if threads not in (4, 8, 12, 16) or steps < 3:
        raise ValueError("Need supported threads and at least 3 steps")
    guard(raw)
    torch.set_num_threads(threads)
    set_seed(raw["seed"], threads)
    tick = time.perf_counter()
    model = TinyLM(configuration(raw, name))
    init = time.perf_counter() - tick
    optimizer = torch.optim.AdamW(model.parameters(), lr=raw["learning_rate"], foreach=False)
    streams = {lang: open_tokens(source, manifest, f"train_{lang}") for lang in ("en", "id")}
    durations = []
    peak = PROCESS.memory_info().rss
    for step in range(steps):
        x, y = _batch(streams, step, 256)
        tick = time.perf_counter()
        loss = _step(model, optimizer, x, y)
        if step:
            durations.append(time.perf_counter() - tick)
        peak = max(peak, guard(raw)["rss_bytes"])
    model.eval()
    with torch.no_grad():
        tick = time.perf_counter()
        model.generate(x[:1, :32], 8, greedy=True)
        inference = time.perf_counter() - tick
    return {"name": name, "threads": threads, "parameters": model.parameter_count,
            "median_step_seconds": statistics.median(durations),
            "training_tokens_per_second": 512 / statistics.median(durations),
            "peak_rss_bytes": peak, "available_system_bytes": psutil.virtual_memory().available,
            "initialization_seconds": init, "inference_tokens_per_second": 8 / inference,
            "last_training_loss": loss, "timed_steps": len(durations)}


def overfit(name: str, threads: int, steps: int = 12) -> dict:
    raw, manifest, _ = verify_frozen()
    torch.set_num_threads(threads)
    set_seed(raw["seed"], threads)
    model = TinyLM(configuration(raw, name))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, foreach=False)
    tokens = open_tokens(CORPUS, manifest, "train_en")
    x, y = batch_at(tokens, np.array([0]), 32)
    with torch.no_grad():
        _, initial = model(x, y)
    for _ in range(steps):
        _step(model, optimizer, x, y)
        guard(raw)
    with torch.no_grad():
        _, final = model(x, y)
    if float(final) >= .7 * float(initial):
        raise AssertionError("Tiny overfit did not reduce loss by at least 30%")
    return {"name": name, "steps": steps, "initial_loss": float(initial),
            "final_loss": float(final), "peak_rss_bytes": PROCESS.memory_info().rss}


def train(name: str, run_id: str, *, resume: Path | None = None,
          stop_after: int | None = None) -> dict:
    raw, manifest, frozen = verify_frozen()
    if not run_id.startswith(raw["id"] + "-"):
        raise ValueError("Run ID must be versioned under this study")
    run = ROOT / "checkpoints" / run_id
    if run.exists() and resume is None:
        raise FileExistsError(run)
    if resume and resume.parent.resolve() != run.resolve():
        raise ValueError("Resume checkpoint belongs to another run")
    guard(raw)
    threads = raw["threads"][name]
    torch.set_num_threads(threads)
    set_seed(raw["seed"], threads)
    config = configuration(raw, name)
    model = TinyLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=raw["learning_rate"], foreach=False)
    steps = raw["smoke_steps"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1.0, (i + 1) / raw["warmup_steps"]))
    rng = np.random.default_rng(raw["seed"])
    saved_config = {"model": asdict(config), "name": name, "study_sha256": file_sha256(CONFIG),
                    "steps": steps, "threads": threads, "learning_rate": raw["learning_rate"]}
    identity = {"corpus_manifest_sha256": file_sha256(CORPUS),
                "tokenizer_sha256": manifest["tokenizer_sha256"],
                "frozen_sha256": file_sha256(FROZEN)}
    first = 0
    previous: dict | None = None
    if resume:
        partial = run / f"partial_{int(resume.stem.split('_')[-1]):06d}.json"
        if not partial.is_file():
            raise ValueError("Resume requires the matching partial experiment record")
        previous = json.loads(partial.read_text(encoding="utf-8"))
        if (previous["checkpoint_sha256"] != file_sha256(resume) or
                previous["run_id"] != run_id or previous["name"] != name):
            raise ValueError("Partial record does not match resume checkpoint")
        state = load_checkpoint(resume, config=saved_config, dataset_identity=identity)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng"], rng)
        first = state["step"]
        if first >= steps or (run / "summary.json").exists():
            raise ValueError("Cannot resume complete run")
    else:
        run.mkdir(parents=True)
    streams = {lang: open_tokens(CORPUS, manifest, f"train_{lang}") for lang in ("en", "id")}
    if any(len(stream) < (steps + 1) * 256 for stream in streams.values()):
        raise ValueError("Smoke token budget exceeds unique corpus")
    initial = previous["initial_validation"] if previous else _losses(model, manifest, "validation")
    if stop_after is not None and not first < stop_after <= steps:
        raise ValueError("Invalid stop step")
    peak = PROCESS.memory_info().rss
    tick = time.perf_counter()
    last = first
    losses = []
    status = "complete"
    try:
        for step in range(first, steps):
            if time.perf_counter() - tick >= raw["max_run_seconds"]:
                status = "time_limit"
                break
            guard(raw)
            x, y = _batch(streams, step, 256)
            loss = _step(model, optimizer, x, y)
            scheduler.step()
            last = step + 1
            peak = max(peak, PROCESS.memory_info().rss)
            losses.append({"step": last, "loss": loss})
            if stop_after == last and last < steps:
                status = "pilot_stop"
                break
    except (KeyboardInterrupt, MemoryError, OSError):
        status = "interrupted"
    if last == first:
        raise TimeoutError("No step completed")
    elapsed = time.perf_counter() - tick
    final = _losses(model, manifest, "validation")
    checkpoint = save_checkpoint(run, last, model, optimizer, scheduler, saved_config, identity, rng)
    load_checkpoint(checkpoint, config=saved_config, dataset_identity=identity)
    total_seconds = elapsed + (previous["training_seconds"] if previous else 0.0)
    full_curve = (previous["loss_curve"] if previous else []) + losses
    peak = max(peak, previous["peak_rss_bytes"] if previous else 0)
    record = {"run_id": run_id, "name": name, "status": status, "steps": last,
              "processed_tokens": last * 512, "unique_training_tokens_exposed": last * 512,
              "english_training_tokens": last * 256, "indonesian_training_tokens": last * 256,
              "training_seconds": total_seconds, "tokens_per_second": last*512/total_seconds,
              "peak_rss_bytes": peak, "initial_validation": initial, "final_validation": final,
              "loss_curve": full_curve, "checkpoint": str(checkpoint),
              "checkpoint_sha256": file_sha256(checkpoint), "checkpoint_bytes": checkpoint.stat().st_size,
              "estimated_flops": training_flops(model.parameter_count, last*512, config),
              "confirmation_sealed": frozen["confirmation_sealed"]}
    if status == "complete":
        (run / "summary.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    else:
        (run / f"partial_{last:06d}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def estimate(probes: list[dict]) -> dict:
    raw, manifest, _ = verify_frozen()
    counts = models()
    chosen = {name: min((item for item in probes if item["name"] == name),
                        key=lambda item: item["median_step_seconds"]) for name in raw["models"]}
    target_flops = training_flops(counts["5m"]["parameters"], 1_600_000,
                                  configuration(raw, "5m"))
    budgets = {}
    for name in raw["models"]:
        config = configuration(raw, name)
        matched = int(target_flops / training_flops(counts[name]["parameters"], 1, config) // 512 * 512)
        budgets[name] = {"equal_tokens_proposed": 1_600_000,
                         "equal_compute_tokens_proposed": matched,
                         "estimated_equal_token_seconds": round(1_600_000/512 * chosen[name]["median_step_seconds"] * 1.5),
                         "estimated_equal_compute_seconds": round(matched/512 * chosen[name]["median_step_seconds"] * 1.5),
                         "estimated_checkpoint_bytes": counts[name]["parameters"] * 12,
                         "peak_probe_rss_bytes": chosen[name]["peak_rss_bytes"],
                         "chosen_threads": chosen[name]["threads"]}
    return {"formula": "6PT + 12*layers*width*context*tokens, approximate training FLOPs",
            "unique_train_tokens": manifest["unique_train_tokens"],
            "approval_required_per_run_seconds": 900, "budgets": budgets}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "verify", "count", "benchmark", "overfit", "train"))
    parser.add_argument("--model", choices=("5m", "20m", "50m"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--run-id")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    if args.action == "freeze":
        result = freeze()
    elif args.action == "verify":
        result = verify_frozen()[2]
    elif args.action == "count":
        result = models()
    elif args.action == "benchmark":
        result = benchmark(args.model, args.threads)
    elif args.action == "overfit":
        result = overfit(args.model, args.threads)
    else:
        if not args.model or not args.run_id:
            parser.error("train requires --model and --run-id")
        result = train(args.model, args.run_id, resume=args.resume, stop_after=args.stop_after)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
