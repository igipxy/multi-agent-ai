"""Streaming localhost client; no external network endpoint or SDK."""

from __future__ import annotations

import json
import threading
import time
from urllib.request import ProxyHandler, Request, build_opener


DIRECT_OPENER = build_opener(ProxyHandler({}))


def prepare_messages(messages: list[dict], config: dict) -> list[dict]:
    prepared = [{"role": item["role"], "content": item["content"]} for item in messages]
    suffix = config.get("prompt_suffix", " /no_think")
    if suffix:
        for item in reversed(prepared):
            if item["role"] == "user":
                item["content"] += suffix
                break
    return prepared


def stream_chat(port: int, messages: list[dict], config: dict, sampling: dict,
                on_piece, cancel: threading.Event, response_slot: list | None = None) -> dict:
    payload = {"model": "local", "messages": prepare_messages(messages, config),
               "stream": True, **sampling}
    if "chat_template_kwargs" in config:
        payload["chat_template_kwargs"] = config["chat_template_kwargs"]
    request = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started, first = time.perf_counter(), None
    pieces, timing, usage = [], None, None
    with DIRECT_OPENER.open(request, timeout=180) as response:
        if response_slot is not None:
            response_slot[:] = [response]
        for line in response:
            if cancel.is_set():
                break
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            item = json.loads(line[6:])
            timing = item.get("timings") or timing
            usage = item.get("usage") or usage
            for choice in item.get("choices") or []:
                part = (choice.get("delta") or {}).get("content") or ""
                if part:
                    if first is None:
                        first = time.perf_counter() - started
                    pieces.append(part)
                    on_piece(part)
    return {"response": "".join(pieces), "ttft_visible_seconds": first,
            "wall_seconds": time.perf_counter() - started, "server_timings": timing,
            "usage": usage, "stopped": cancel.is_set()}
