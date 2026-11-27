"""Short CPU probes and explicit future-cost estimates; no checkpoints or long training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from . import study
from .corpus import verify


def estimate(corpus: Path, config: Path, probes: list[dict], *, equal_tokens: int = 1_500_000) -> dict:
    manifest = verify(corpus / "manifest.json")
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    if equal_tokens < 1 or any(probe["median_step_seconds"] <= 0 for probe in probes):
        raise ValueError("Invalid token budget or probe timings")
    balanced_unique = 2 * min(manifest["language_stats"]["train"][lang]["tokens"] for lang in ("en", "id"))
    configs = {name: study.configuration(raw, name) for name in raw["models"]}
    parameters = {name: probe["parameters"] for name, probe in ((p["name"], p) for p in probes)}
    reference = study.training_flops(parameters["5m"], equal_tokens, configs["5m"])
    budgets = {}
    for probe in probes:
        name = probe["name"]
        per_token = study.training_flops(parameters[name], 1, configs[name])
        matched = max(512, int(reference / per_token / 512) * 512)
        budgets[name] = {
            "equal_tokens": equal_tokens,
            "equal_token_estimated_seconds_with_50pct_margin": round(equal_tokens / 512 * probe["median_step_seconds"] * 1.5),
            "approximately_equal_flop_tokens": matched,
            "matched_flop_estimated_seconds_with_50pct_margin": round(matched / 512 * probe["median_step_seconds"] * 1.5),
            "checkpoint_estimated_bytes_model_plus_optimizer": parameters[name] * 12,
            "measured_probe_peak_rss_bytes": probe["peak_rss_bytes"],
        }
    return {"corpus_manifest_sha256": study.file_sha256(corpus / "manifest.json"),
            "unique_training_tokens": manifest["unique_train_tokens"],
            "balanced_unique_token_ceiling": balanced_unique,
            "warning": "Equal-token proposal exceeds the unique balanced stream if equal_tokens > balanced_unique; repeats must be reported explicitly.",
            "formula": "6*parameters*tokens + 12*layers*width*context*tokens; approximate FLOPs",
            "timing_note": "Only three warmed optimizer steps per model. Estimates use a 50 percent margin and are not measured training durations.",
            "approval_threshold_seconds_per_run": 900, "budgets": budgets}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    probes = [study.benchmark(name, raw["threads"][name], 4,
                              corpus_path=args.corpus / "manifest.json", config_path=args.config)
              for name in raw["models"]]
    result = {"probes": probes, "estimates": estimate(args.corpus, args.config, probes)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
