"""Small exact-answer smoke evaluation through the local llama.cpp chat server."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen
from datetime import datetime, timezone

from benchmark import PROJECT, sha256
from latency import server_path, wait_for_health


def normalize(value: str) -> str:
    return re.sub(r"[\s.!,;:]+$", "", value.strip()).casefold()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT / "configs" / "phase1.json"))
    parser.add_argument("--dataset", default=str(PROJECT / "data" / "quality_smoke.jsonl"))
    parser.add_argument("--model", help="Override GGUF path from config")
    parser.add_argument("--server")
    parser.add_argument("--backend", choices=["cpu", "vulkan"], default="cpu")
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument("--results", default=str(PROJECT / "results"))
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model = Path(args.model).resolve() if args.model else (PROJECT / config["model"]).resolve()
    if not model.is_file():
        raise FileNotFoundError(model)
    items = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
    executable = server_path(args.server)
    results = Path(args.results).resolve()
    results.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = results / f"{stamp}_quality_server.log"
    command = [
        str(executable), "-m", str(model), "-ngl", str(config["backends"][args.backend]),
        "-t", str(config["threads"]), "-c", "2048", "-fa", config["flash_attention"],
        "--host", "127.0.0.1", "--port", str(args.port), "--parallel", "1", "--no-cache-prompt", "--no-webui",
    ]
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_for_health(args.port, process, 120)
            outputs = []
            for item in items:
                payload = {
                    "model": "local",
                    "messages": [{"role": "user", "content": item["prompt"] + config.get("prompt_suffix", " /no_think")}],
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "seed": 42,
                    "max_tokens": 64,
                }
                if "chat_template_kwargs" in config:
                    payload["chat_template_kwargs"] = config["chat_template_kwargs"]
                request = Request(
                    f"http://127.0.0.1:{args.port}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(request, timeout=120) as response:
                    answer = json.load(response)["choices"][0]["message"]["content"] or ""
                outputs.append({**item, "answer": answer, "correct": normalize(answer) == normalize(item["expected"])})
            categories = sorted({item["category"] for item in items})
            record = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_path": str(model),
                "model_sha256": sha256(model),
                "backend_requested": args.backend,
                "server_command": command,
                "sampling": {"temperature": 0.7, "top_p": 0.8, "seed": 42, "max_tokens": 64},
                "dataset_path": str(Path(args.dataset).resolve()),
                "correct": sum(row["correct"] for row in outputs),
                "total": len(outputs),
                "accuracy": statistics.mean(row["correct"] for row in outputs),
                "by_category": {
                    category: {
                        "correct": sum(row["correct"] for row in outputs if row["category"] == category),
                        "total": sum(row["category"] == category for row in outputs),
                    }
                    for category in categories
                },
                "items": outputs,
                "limitation": "Ten hand-written exact-answer checks are a smoke test, not a general intelligence benchmark.",
            }
            destination = results / f"{stamp}_quality.json"
            destination.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"{record['correct']}/{record['total']} exact answers; saved {destination}")
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
