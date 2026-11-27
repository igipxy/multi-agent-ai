"""Offline JSON-lines inference worker for the Ultralocal AI desktop app."""

from __future__ import annotations

import argparse
import codecs
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .generate import LoadedModel, load_trained
from .tokenizer import SPECIAL_TOKENS


def peak_ram_bytes() -> int | None:
    try:
        import psutil
        memory = psutil.Process().memory_info()
        return int(getattr(memory, "peak_wset", memory.rss))
    except ImportError:
        return None


def send(event: dict) -> None:
    sys.stdout.write(json.dumps(event, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def prompt_ids(loaded: LoadedModel, messages: list[dict], max_tokens: int) -> tuple[list[int], int]:
    """Raw continuation of the latest user text; reserve output space first."""
    text = next((str(item["content"]) for item in reversed(messages)
                 if item.get("role") == "user"), "")
    ids = loaded.tokenizer.encode(text, add_special_tokens=False).ids
    if not ids:
        ids = [loaded.tokenizer.token_to_id(SPECIAL_TOKENS[0])]
    budget = loaded.model.config.context_length - max_tokens
    if budget < 1:
        raise ValueError("Output token limit leaves no room for a prompt")
    removed = max(0, len(ids) - budget)
    return ids[-budget:], removed


def byte_level_inverse() -> dict[str, int]:
    """Inverse of GPT-style byte-level BPE's reversible byte alphabet."""
    visible = list(range(ord("!"), ord("~") + 1))
    visible += list(range(ord("¡"), ord("¬") + 1))
    visible += list(range(ord("®"), ord("ÿ") + 1))
    codepoints = visible.copy()
    extra = 0
    for value in range(256):
        if value not in visible:
            visible.append(value)
            codepoints.append(256 + extra)
            extra += 1
    return {chr(codepoint): value for value, codepoint in zip(visible, codepoints)}


BYTE_INVERSE = byte_level_inverse()


class ByteStreamDecoder:
    """Emit complete Unicode characters; ignore invalid model-produced bytes."""

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="ignore")

    def add(self, token_id: int) -> str:
        token = self.tokenizer.id_to_token(token_id)
        if token in SPECIAL_TOKENS:
            text = self.decoder.decode(b"", final=True) + token
            self.decoder = codecs.getincrementaldecoder("utf-8")(errors="ignore")
            return text
        try:
            raw = bytes(BYTE_INVERSE[char] for char in token)
        except KeyError as exc:
            raise ValueError(f"Invalid byte-level BPE token: {token!r}") from exc
        return self.decoder.decode(raw, final=False)

    def finish(self) -> str:
        return self.decoder.decode(b"", final=True)


def generate(loaded: LoadedModel, messages: list[dict], sampling: dict,
             cancel: threading.Event, emit=send) -> dict:
    context = loaded.model.config.context_length
    limit = int(sampling.get("max_tokens", 32))
    if not 1 <= limit < context:
        raise ValueError(f"TinyLM output limit must be between 1 and {context - 1} tokens")
    ids, truncated = prompt_ids(loaded, messages, limit)
    temperature = float(sampling.get("temperature", 0.7))
    top_k = int(sampling.get("top_k", 20))
    if not math.isfinite(temperature) or temperature < 0 or top_k < 0:
        raise ValueError("Invalid TinyLM temperature or top-k")
    seed = int(sampling.get("seed", 2026))
    if seed >= 0:
        torch.manual_seed(seed)
    x = torch.tensor([ids], dtype=torch.long)
    generated: list[int] = []
    decoder = ByteStreamDecoder(loaded.tokenizer)
    eod = loaded.tokenizer.token_to_id(SPECIAL_TOKENS[0])
    started = time.perf_counter()
    with torch.inference_mode():
        for _ in range(limit):
            if cancel.is_set():
                break
            logits, _ = loaded.model(x[:, -context:])
            next_logits = logits[:, -1, :]
            if temperature > 0:
                next_logits = next_logits / temperature
                if top_k:
                    values, _ = torch.topk(next_logits, min(top_k, next_logits.shape[-1]))
                    next_logits = next_logits.masked_fill(next_logits < values[:, -1:], -math.inf)
                next_id = int(torch.multinomial(F.softmax(next_logits, dim=-1), 1).item())
            else:
                next_id = int(next_logits.argmax(dim=-1).item())
            if next_id == eod:
                break
            generated.append(next_id)
            x = torch.cat((x, torch.tensor([[next_id]], dtype=torch.long)), dim=1)
            piece = decoder.add(next_id)
            if piece:
                emit({"type": "piece", "text": piece})
    tail = decoder.finish()
    if tail:
        emit({"type": "piece", "text": tail})
    seconds = time.perf_counter() - started
    return {"type": "done", "generated_tokens": len(generated),
            "prompt_tokens": len(ids), "truncated_prompt_tokens": truncated,
            "generation_seconds": seconds,
            "tokens_per_second": len(generated) / seconds if seconds else 0,
            "peak_ram_bytes": peak_ram_bytes(),
            "stopped": cancel.is_set()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    try:
        torch.set_num_threads(8)
        loaded = load_trained(args.checkpoint, args.manifest)
    except Exception as exc:
        send({"type": "error", "message": f"TinyLM load failed: {exc}"})
        return
    send({"type": "ready", "context_length": loaded.model.config.context_length,
          "parameter_count": loaded.model.parameter_count,
          "load_seconds": loaded.load_seconds, "checkpoint_bytes": loaded.checkpoint_bytes,
          "peak_ram_bytes": peak_ram_bytes()})
    commands: queue.Queue[dict] = queue.Queue()
    cancel = threading.Event()

    def read_commands() -> None:
        for line in sys.stdin:
            try:
                command = json.loads(line)
            except json.JSONDecodeError:
                continue
            if command.get("type") in ("stop", "shutdown"):
                cancel.set()
            if command.get("type") == "generate":
                cancel.clear()
            if command.get("type") != "stop":
                commands.put(command)
        cancel.set()
        commands.put({"type": "shutdown"})

    threading.Thread(target=read_commands, daemon=True).start()
    while True:
        command = commands.get()
        if command.get("type") == "shutdown":
            break
        if command.get("type") != "generate":
            send({"type": "error", "message": "Unknown TinyLM worker command"})
            continue
        try:
            send(generate(loaded, command["messages"], command["sampling"], cancel))
        except Exception as exc:
            send({"type": "error", "message": f"TinyLM generation failed: {exc}"})


if __name__ == "__main__":
    main()
