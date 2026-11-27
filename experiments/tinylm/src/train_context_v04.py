"""Bounded assistant-answer-only SFT, from v0.3 weights or random initialization."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .config import ModelConfig
from .context_v04 import load_split
from .data import evaluate_loss, load_manifest, open_tokens
from .instruction_data import encode_assistant_only
from .model import TinyLM
from .tokenizer import file_sha256, load_tokenizer
from .utils import atomic_json, rss_bytes, set_seed


def encode_rows(rows: list[dict], tokenizer, context: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    result = []
    for row in rows:
        user = f"Context: {row['context']}\nQuestion: {row['question']}\nAnswer:"
        result.append(encode_assistant_only({"user": user, "assistant": row["answer"]},
                                            tokenizer, context))
    return result


def batch(rows: list[tuple[torch.Tensor, torch.Tensor]], indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    chosen = [rows[int(i)] for i in indices]
    length = max(len(x) for x, _ in chosen)
    x = torch.zeros((len(chosen), length), dtype=torch.long)
    y = torch.full((len(chosen), length), -100, dtype=torch.long)
    for i, (tokens, targets) in enumerate(chosen):
        x[i, :len(tokens)] = tokens
        y[i, :len(targets)] = targets
    return x, y


@torch.no_grad()
def answer_loss(model: TinyLM, rows: list[tuple[torch.Tensor, torch.Tensor]], batch_size: int = 16) -> float:
    model.eval()
    weighted, count = 0.0, 0
    for start in range(0, len(rows), batch_size):
        x, y = batch(rows, np.arange(start, min(start + batch_size, len(rows))))
        _, loss = model(x, y)
        n = int((y != -100).sum())
        weighted += float(loss) * n
        count += n
    model.train()
    return weighted / count


def run(*, source: Path, manifest_path: Path, data_dir: Path, run_dir: Path,
        init: str, steps: int, batch_size: int, lr: float, max_seconds: float,
        seed: int = 404, threads: int = 8, tiny: bool = False) -> dict:
    if run_dir.exists():
        raise FileExistsError(f"Versioned run already exists: {run_dir}")
    if init not in {"pretrained", "random"} or steps < 1 or batch_size < 1 or max_seconds > 900:
        raise ValueError("Choose pretrained/random, positive steps/batch, and at most 900 seconds")
    set_seed(seed, threads)
    state = load_checkpoint(source)
    config = ModelConfig(**state["config"]["model"])
    manifest = load_manifest(manifest_path, config.vocab_size)
    if state["dataset_identity"]["tokenizer_sha256"] != manifest["tokenizer_sha256"]:
        raise ValueError("Source checkpoint/tokenizer mismatch")
    if state["dataset_identity"]["manifest_sha256"] != file_sha256(manifest_path):
        raise ValueError("Source checkpoint/manifest mismatch")
    tokenizer = load_tokenizer(manifest_path.parent / manifest["tokenizer_path"],
                               config.vocab_size, manifest["tokenizer_sha256"])
    train_rows = load_split(data_dir, "train")
    val_rows = load_split(data_dir, "validation")
    if tiny:
        train_rows = train_rows[:8]
    encoded = encode_rows(train_rows, tokenizer, config.context_length)
    validation = encode_rows(val_rows, tokenizer, config.context_length)
    model = TinyLM(config)
    if init == "pretrained":
        model.load_state_dict(state["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / max(1, min(10, steps // 10)))
        * (0.1 + 0.9 * (1 + math.cos(math.pi * min(step, steps) / steps)) / 2))
    identity = dict(state["dataset_identity"])
    identity["v04_manifest_sha256"] = file_sha256(data_dir / "manifest.json")
    training_config = {"model": state["config"]["model"], "v04": {
        "init": init, "steps": steps, "batch_size": batch_size, "lr": lr,
        "seed": seed, "threads": threads, "tiny": tiny, "max_seconds": max_seconds}}
    run_dir.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    peak = rss_bytes()
    processed = answer_tokens = 0
    curve = []
    stopped_early = False
    with (run_dir / "train.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, steps + 1):
            if time.perf_counter() - started >= max_seconds:
                stopped_early = True
                break
            indices = rng.integers(0, len(encoded), size=batch_size)
            x, y = batch(encoded, indices)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(x, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            processed += int((x != 0).sum())
            answer_tokens += int((y != -100).sum())
            peak = max(peak, rss_bytes())
            if step == 1 or step % 25 == 0 or step == steps:
                item = {"step": step, "train_loss": loss.detach().item(),
                        "validation_answer_loss": answer_loss(model, validation),
                        "elapsed_seconds": time.perf_counter() - started,
                        "processed_tokens": processed, "answer_tokens": answer_tokens,
                        "peak_rss_bytes": peak}
                curve.append(item)
                log.write(json.dumps(item) + "\n")
                log.flush()
                print(json.dumps(item), flush=True)
    finished = step if not stopped_early else step - 1
    if finished < 1:
        raise RuntimeError("Wall time cap reached before first optimizer step")
    checkpoint = save_checkpoint(run_dir, finished, model, optimizer, scheduler,
                                 training_config, identity, rng)
    general = {}
    for lang in ("en", "id"):
        tokens = open_tokens(manifest_path, manifest, f"validation_{lang}")
        general[lang], _ = evaluate_loss(model, tokens, config.context_length, 8, max_batches=4)
    duration = time.perf_counter() - started
    summary = {"checkpoint": str(checkpoint), "source": str(source), "init": init,
               "steps": finished, "requested_steps": steps, "stopped_early": stopped_early,
               "seconds": duration, "processed_tokens": processed, "answer_tokens": answer_tokens,
               "tokens_per_second": processed / duration, "peak_rss_bytes": peak,
               "checkpoint_bytes": checkpoint.stat().st_size,
               "final_train_loss": curve[-1]["train_loss"],
               "final_validation_answer_loss": curve[-1]["validation_answer_loss"],
               "general_validation_loss": general, "parameter_count": model.parameter_count,
               "curve": curve, "config": training_config, "dataset_identity": identity}
    atomic_json(run_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--init", choices=["pretrained", "random"], required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--max-seconds", type=float, default=840)
    parser.add_argument("--seed", type=int, default=404)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(source=args.source, manifest_path=args.manifest, data_dir=args.data_dir,
                         run_dir=args.run_dir, init=args.init, steps=args.steps,
                         batch_size=args.batch_size, lr=args.lr, max_seconds=args.max_seconds,
                         seed=args.seed, threads=args.threads, tiny=args.tiny), indent=2))


if __name__ == "__main__":
    main()
