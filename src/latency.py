"""Measure server startup and streaming first visible token on loopback."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time
from datetime import datetime, timezone
from urllib.error import URLError
from urllib.request import Request, urlopen

from benchmark import PROJECT, locate_bench, peak_working_set, sha256


def server_path(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    found = shutil.which("llama-server")
    if found:
        return Path(found).resolve()
    return locate_bench(None).with_name("llama-server.exe")


def wait_for_health(port: int, process: subprocess.Popen, timeout: float) -> tuple[float, int | None]:
    started = time.perf_counter()
    peak = None
    while time.perf_counter() - started < timeout:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {process.returncode}; inspect server log")
        sample = peak_working_set(process.pid)
        if sample is not None:
            peak = max(peak or 0, sample)
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                if response.status == 200 and json.load(response).get("status") == "ok":
                    return time.perf_counter() - started, peak
        except (URLError, TimeoutError, ValueError):
            pass
        time.sleep(0.05)
    raise TimeoutError("llama-server did not become healthy within the timeout")


def measure_request(port: int, index: int, config: dict) -> dict:
    prompt = f"Request {index}: What is 7 plus 5? Answer in one short sentence." + config.get("prompt_suffix", " /no_think")
    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "temperature": 0.7,
        "top_p": 0.8,
        "max_tokens": 64,
    }
    if "chat_template_kwargs" in config:
        payload["chat_template_kwargs"] = config["chat_template_kwargs"]
    request = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first_visible = None
    content = []
    with urlopen(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            item = json.loads(line[6:])
            choices = item.get("choices") or []
            delta = choices[0].get("delta", {}) if choices else {}
            piece = delta.get("content") or ""
            if piece:
                if first_visible is None:
                    first_visible = time.perf_counter() - started
                content.append(piece)
    return {
        "request_index": index,
        "ttft_visible_seconds": first_visible,
        "request_total_seconds": time.perf_counter() - started,
        "response": "".join(content),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT / "configs" / "phase1.json"))
    parser.add_argument("--server")
    parser.add_argument("--backend", choices=["cpu", "vulkan"], required=True)
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--results", default=str(PROJECT / "results"))
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model = (PROJECT / config["model"]).resolve()
    if not model.is_file():
        raise FileNotFoundError(model)
    executable = server_path(args.server)
    results = Path(args.results).resolve()
    results.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = results / f"{stamp}_{args.backend}_server.log"
    command = [
        str(executable), "-m", str(model), "-ngl", str(config["backends"][args.backend]),
        "-t", str(config["threads"]), "-c", "2048", "-fa", config["flash_attention"],
        "--host", "127.0.0.1", "--port", str(args.port), "--parallel", "1", "--no-cache-prompt", "--no-webui",
    ]
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            startup, peak = wait_for_health(args.port, process, 120)
            requests = []
            for index in range(1, 4):
                requests.append(measure_request(args.port, index, config))
                sample = peak_working_set(process.pid)
                if sample is not None:
                    peak = max(peak or 0, sample)
            spaced = []
            for index in range(4, 6):
                time.sleep(3)
                spaced.append(measure_request(args.port, index, config))
            warm = [r["ttft_visible_seconds"] for r in requests[1:] if r["ttft_visible_seconds"]]
            spaced_times = [r["ttft_visible_seconds"] for r in spaced if r["ttft_visible_seconds"]]
            record = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "backend_requested": args.backend,
                "model_path": str(model),
                "model_sha256": sha256(model),
                "server_command": command,
                "startup_to_health_seconds": startup,
                "first_request_ttft_seconds": requests[0]["ttft_visible_seconds"],
                "warm_request_ttft_median_seconds": statistics.median(warm) if warm else None,
                "spaced_request_ttft_median_seconds": statistics.median(spaced_times) if spaced_times else None,
                "process_peak_working_set_bytes": peak,
                "requests": requests,
                "spaced_requests_after_3s_idle": spaced,
                "limitations": [
                    "Startup-to-health includes process startup and model initialization, not only disk loading.",
                    "TTFT is first visible answer content over loopback HTTP, including network and chat-template overhead.",
                    "Peak working set is process memory; GPU shared memory is not measured here.",
                ],
            }
            destination = results / f"{stamp}_{args.backend}_latency.json"
            destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            print(f"{args.backend}: startup {startup:.2f}s; first TTFT {requests[0]['ttft_visible_seconds']:.2f}s; "
                  f"immediate-repeat median TTFT {record['warm_request_ttft_median_seconds']:.2f}s; "
                  f"spaced median TTFT {record['spaced_request_ttft_median_seconds']:.2f}s")
            print(f"saved {destination}")
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
