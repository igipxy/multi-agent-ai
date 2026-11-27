"""Summarize a completed short training run and measure local decode throughput."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from .generate import generate_text, load_trained
from .train import process_peak_bytes
from .utils import atomic_json


def benchmark(run_dir: Path, manifest_path: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite benchmark: {output}")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (run_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise ValueError("No completed training steps to benchmark")
    times = [row["step_seconds"] for row in rows]
    training_speeds = [row["training_tokens_per_second"] for row in rows]
    torch.set_num_threads(8)
    loaded = load_trained(Path(summary["checkpoint"]), manifest_path)
    generations = [generate_text(loaded, "Once upon a time", max_new_tokens=32,
                                 greedy=True, stop_on_eod=False) for _ in range(3)]
    result = {"run_dir": str(run_dir), "steps": len(rows),
              "mean_step_seconds": statistics.mean(times),
              "median_step_seconds": statistics.median(times),
              "mean_training_tokens_per_second": statistics.mean(training_speeds),
              "median_training_tokens_per_second": statistics.median(training_speeds),
              "run_training_tokens_per_second": summary["training_tokens_per_second"],
              "median_inference_tokens_per_second": statistics.median(
                  sample["tokens_per_second"] for sample in generations),
              "generation_samples": generations,
              "model_initialization_seconds": summary["model_initialization_seconds"],
              "model_loading_seconds": loaded.load_seconds,
              "peak_process_ram_bytes": max(summary["peak_process_ram_bytes"], process_peak_bytes()),
              "checkpoint_bytes": loaded.checkpoint_bytes,
              "parameter_count": loaded.model.parameter_count}
    atomic_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.run_dir.resolve(), args.manifest.resolve(), args.output.resolve()),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
