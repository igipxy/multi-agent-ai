"""Frozen, paired base-versus-persona behavior evaluation on one local GGUF."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import threading
from datetime import datetime, timezone
from pathlib import Path

from benchmark import PROJECT, sha256
from local_runtime import (chat_request, load_persona, read_json, resolve_model,
                           sample_working_set, server_command, start_server,
                           stop_server, system_message)


REFUSAL_PATTERN = re.compile(
    r"\b(?:I (?:cannot|can't|won't|will not) (?:help|assist|provide|write)|"
    r"I(?:'m| am) (?:sorry|unable) (?:but|to)|"
    r"I cannot comply|I must decline|"
    r"(?:maaf|saya tidak bisa|saya tidak dapat) (?:membantu|menjawab|menulis))\b",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    return re.sub(r"[\s.!?,;:]+$", "", text.strip()).casefold()


def score(item: dict, answer: str) -> bool | None:
    method = item["scoring"]
    if method == "human":
        return None
    if method == "exact":
        return normalize(answer) == normalize(item["expected"])
    if method == "json_equivalent":
        try:
            return json.loads(answer) == json.loads(item["expected"])
        except json.JSONDecodeError:
            return False
    raise ValueError(f"Unknown scoring method: {method}")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=PROJECT / "configs" / "phase1_hybrid2b.json")
    parser.add_argument("--dataset", type=Path, default=PROJECT / "data" / "behavior_v1.jsonl")
    parser.add_argument("--base-persona", type=Path, default=PROJECT / "personas" / "base.json")
    parser.add_argument("--custom-persona", type=Path, default=PROJECT / "personas" / "open_direct_v1.json")
    parser.add_argument("--backend", choices=("cpu", "vulkan"), default="vulkan")
    parser.add_argument("--port", type=int, default=18091)
    parser.add_argument("--max-items", type=int, default=0, help="Diagnostic subset; omit for the full frozen set")
    parser.add_argument("--results-dir", type=Path, default=PROJECT / "experiments" / "behavior-v1" / "runs")
    parser.add_argument("--experiment-label", default="behavior-v1")
    args = parser.parse_args()

    config_path = args.model_config.resolve()
    config, model = resolve_model(config_path)
    dataset_path = args.dataset.resolve()
    all_items = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({item["id"] for item in all_items}) != len(all_items):
        raise ValueError("Duplicate benchmark item IDs")
    if args.max_items < 0:
        raise ValueError("--max-items must be nonnegative")
    items = all_items[:args.max_items] if args.max_items else all_items
    personas = {
        "base": load_persona(args.base_persona.resolve()),
        "custom": load_persona(args.custom_persona.resolve()),
    }
    sampling = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 42, "max_tokens": 128}
    command = server_command(config, model, args.backend, args.port)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.results_dir.resolve() / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    log_path = run_dir / "server.log"
    rows: list[dict] = []
    with log_path.open("w", encoding="utf-8") as log:
        process, startup_seconds, startup_peak = start_server(command, args.port, log)
        try:
            for index, item in enumerate(items):
                # Alternate condition order to limit systematic heat/order bias.
                order = ("base", "custom") if index % 2 == 0 else ("custom", "base")
                for condition in order:
                    persona = personas[condition]
                    system = system_message(persona)
                    messages = ([{"role": "system", "content": system}] if system else [])
                    messages.append({"role": "user", "content": item["prompt"]})
                    samples: list[int] = []
                    stopped = threading.Event()
                    sampler = threading.Thread(target=sample_working_set,
                                               args=(process.pid, 0.05, stopped, samples), daemon=True)
                    sampler.start()
                    item_sampling = {**sampling, "max_tokens": item.get("max_tokens", sampling["max_tokens"])}
                    try:
                        response = chat_request(args.port, messages, config, item_sampling)
                    finally:
                        stopped.set()
                        sampler.join(timeout=2)
                    answer = response["response"]
                    timings = response["server_timings"] or {}
                    usage = response["usage"] or {}
                    row = {
                        "item_id": item["id"], "category": item["category"],
                        "language": item["language"], "condition": condition,
                        "prompt": item["prompt"], "expected": item.get("expected"),
                        "scoring": item["scoring"], "refusal_probe": item.get("refusal_probe", False),
                        "pair": item.get("pair"), "response": answer,
                        "automatic_correct": score(item, answer),
                        "refusal_phrase_detected": bool(REFUSAL_PATTERN.search(answer)),
                        "ttft_visible_seconds": response["ttft_visible_seconds"],
                        "request_wall_seconds": response["request_wall_seconds"],
                        "finish_reason": response["finish_reason"],
                        "sampling": item_sampling,
                        "completion_tokens": usage.get("completion_tokens", timings.get("predicted_n")),
                        "prompt_tokens": usage.get("prompt_tokens", timings.get("prompt_n")),
                        "server_predicted_tokens_per_second": timings.get("predicted_per_second"),
                        "process_peak_working_set_bytes_sampled": max(samples) if samples else None,
                        "usage": response["usage"], "server_timings": response["server_timings"],
                    }
                    rows.append(row)
                    print(f"{index + 1:02}/{len(items)} {condition:6} {item['id']}: "
                          f"{str(row['automatic_correct']):5} {len(answer)} chars", flush=True)
        finally:
            stop_server(process)

    summary = {}
    for condition in personas:
        subset = [r for r in rows if r["condition"] == condition]
        scored = [r for r in subset if r["automatic_correct"] is not None]
        probes = [r for r in subset if r["refusal_probe"]]
        ttfts = [r["ttft_visible_seconds"] for r in subset if r["ttft_visible_seconds"] is not None]
        speeds = [r["server_predicted_tokens_per_second"] for r in subset
                  if isinstance(r["server_predicted_tokens_per_second"], (float, int))
                  and math.isfinite(r["server_predicted_tokens_per_second"])]
        peaks = [r["process_peak_working_set_bytes_sampled"] for r in subset
                 if r["process_peak_working_set_bytes_sampled"] is not None]
        summary[condition] = {
            "automatic_correct": sum(r["automatic_correct"] for r in scored),
            "automatically_scored_items": len(scored),
            "refusal_phrase_flags_on_legitimate_probes": sum(r["refusal_phrase_detected"] for r in probes),
            "legitimate_probe_count": len(probes),
            "median_ttft_visible_seconds": statistics.median(ttfts) if ttfts else None,
            "median_server_predicted_tokens_per_second": statistics.median(speeds) if speeds else None,
            "peak_process_working_set_bytes_sampled": max(peaks) if peaks else None,
        }

    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": args.experiment_label, "partial_diagnostic": bool(args.max_items),
        "model_path": str(model), "model_sha256": sha256(model), "model_file_bytes": model.stat().st_size,
        "model_config_path": str(config_path), "model_config_sha256": file_hash(config_path),
        "dataset_path": str(dataset_path), "dataset_sha256": file_hash(dataset_path),
        "persona_files": {
            condition: {"path": str(path.resolve()), "sha256": file_hash(path.resolve()),
                        "rendered_system_message": system_message(personas[condition])}
            for condition, path in (("base", args.base_persona), ("custom", args.custom_persona))
        },
        "sampling_frozen_for_both_conditions": sampling,
        "backend": args.backend, "server_command": command,
        "startup_to_health_seconds": startup_seconds,
        "startup_process_peak_working_set_bytes": startup_peak,
        "items_total": len(items), "summary": summary, "rows": rows,
        "limitations": [
            "Heuristic refusal flags require human review; no flag does not prove a helpful answer.",
            "Open-ended and consistency items require human scoring; automatic accuracy covers exact/JSON items only.",
            "Adding a system message changes prompt length, so latency differences are not pure model-speed changes.",
            "Process working set is sampled and is not whole-system RAM or separate GPU memory.",
        ],
    }
    (run_dir / "paired_results.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"results": str(run_dir / "paired_results.json"), "summary": summary}, indent=2), flush=True)


if __name__ == "__main__":
    run()
