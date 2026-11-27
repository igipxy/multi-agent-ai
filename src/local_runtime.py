"""Small localhost-only llama.cpp client shared by chat and behavior evaluation."""

from __future__ import annotations

import json
import socket
import subprocess
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from benchmark import PROJECT, peak_working_set
from latency import server_path, wait_for_health


DIRECT_OPENER = build_opener(ProxyHandler({}))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_model(config_path: Path) -> tuple[dict, Path]:
    config = read_json(config_path)
    model = (PROJECT / config["model"]).resolve()
    if not model.is_file():
        raise FileNotFoundError(model)
    return config, model


def load_persona(path: Path) -> dict:
    persona = read_json(path)
    for key in ("id", "name", "system_prompt", "sampling", "privacy"):
        if key not in persona:
            raise ValueError(f"Missing persona setting: {key}")
    if persona["privacy"].get("telemetry"):
        raise ValueError("This local client has no telemetry implementation; set telemetry=false")
    return persona


def system_message(persona: dict) -> str:
    base = persona["system_prompt"].strip()
    if not base:
        return ""
    fields = ("personality", "tone", "formality", "response_length", "creativity",
              "language", "instruction_style", "content_preferences")
    settings = [f"{key.replace('_', ' ').title()}: {persona[key]}" for key in fields if persona.get(key)]
    return base + ("\n\nUser-controlled preferences:\n" + "\n".join(settings) if settings else "")


def server_command(config: dict, model: Path, backend: str, port: int) -> list[str]:
    return [
        str(server_path(None)), "-m", str(model), "-ngl", str(config["backends"][backend]),
        "-t", str(config["threads"]), "-c", "2048", "-fa", config["flash_attention"],
        "--host", "127.0.0.1", "--port", str(port), "--parallel", "1",
        "--no-cache-prompt", "--no-webui",
    ]


def start_server(command: list[str], port: int, log_file=None) -> tuple[subprocess.Popen, float, int | None]:
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise OSError(f"Port {port} is already in use")
    destination = log_file if log_file is not None else subprocess.DEVNULL
    process = subprocess.Popen(command, stdout=destination, stderr=subprocess.STDOUT)
    try:
        startup_seconds, peak = wait_for_health(port, process, 120)
        return process, startup_seconds, peak
    except BaseException:
        stop_server(process)
        raise


def stop_server(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def chat_request(port: int, messages: list[dict], config: dict, sampling: dict) -> dict:
    # Phase 1 used /no_think for Qwen3 and an empty suffix plus template kwargs
    # for Qwen3.5. Preserve that per-model distinction when switching models.
    prepared_messages = [message.copy() for message in messages]
    suffix = config.get("prompt_suffix", " /no_think")
    if suffix:
        for message in reversed(prepared_messages):
            if message["role"] == "user":
                message["content"] += suffix
                break
    payload = {"model": "local", "messages": prepared_messages, "stream": True, **sampling}
    if "chat_template_kwargs" in config:
        payload["chat_template_kwargs"] = config["chat_template_kwargs"]
    request = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    began = time.perf_counter()
    first_visible = None
    pieces: list[str] = []
    usage = None
    timings = None
    finish_reason = None
    with DIRECT_OPENER.open(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event.get("usage"):
                usage = event["usage"]
            if event.get("timings"):
                timings = event["timings"]
            for choice in event.get("choices") or []:
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
                piece = (choice.get("delta") or {}).get("content") or ""
                if piece:
                    if first_visible is None:
                        first_visible = time.perf_counter() - began
                    pieces.append(piece)
    elapsed = time.perf_counter() - began
    return {
        "response": "".join(pieces),
        "ttft_visible_seconds": first_visible,
        "request_wall_seconds": elapsed,
        "usage": usage,
        "server_timings": timings,
        "finish_reason": finish_reason,
    }


def sample_working_set(pid: int, interval: float, stop_flag, output: list[int]) -> None:
    while not stop_flag.is_set():
        value = peak_working_set(pid)
        if value is not None:
            output.append(value)
        stop_flag.wait(interval)
