"""Owned, offline TinyLM subprocess for the packaged Qt client.

PyTorch stays in the separate TinyLM runtime; the Qt package never loads a
second copy of the model or bundles a second copy of PyTorch.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

from desktop.launcher import PROJECT


TINY_NAME = "TinyLM-1M Experimental"
TINY_ROOT = PROJECT / "experiments" / "tinylm"
TINY_CHECKPOINT = TINY_ROOT / "results" / "runs" / "alice-smoke-audit-20261012" / "step_000060.pt"
TINY_MANIFEST = TINY_ROOT / "data" / "processed" / "alice-v1" / "manifest.json"
TINY_PYTHON = PROJECT.parents[1] / "work" / "tinylm-venv314" / "Scripts" / "python.exe"
WARNING = ("Experimental model trained from scratch. This checkpoint is not yet "
           "conversational and may generate incoherent text.")


def available_chat_models() -> list[str]:
    from desktop.launcher import available_models

    names = list(available_models())
    if TINY_CHECKPOINT.is_file() and TINY_MANIFEST.is_file():
        names.append(TINY_NAME)
    return names


class TinyLMBackend:
    """One owned worker process, one active generation, JSON-lines protocol."""

    def __init__(self, python: Path = TINY_PYTHON, checkpoint: Path = TINY_CHECKPOINT,
                 manifest: Path = TINY_MANIFEST) -> None:
        self.python, self.checkpoint, self.manifest = python, checkpoint, manifest
        self.process: subprocess.Popen | None = None
        self.reader_thread: threading.Thread | None = None
        self.events: queue.Queue[dict] = queue.Queue()
        self.lock = threading.RLock()
        self.load_metrics: dict = {}

    @property
    def ready(self) -> bool:
        return self.process is not None and self.process.poll() is None and bool(self.load_metrics)

    def _read(self, process: subprocess.Popen, events: queue.Queue[dict]) -> None:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                try:
                    events.put(json.loads(line))
                except json.JSONDecodeError:
                    events.put({"type": "error", "message": "Invalid TinyLM worker response"})
        finally:
            events.put({"type": "exit", "message": "TinyLM worker exited unexpectedly"})

    def _write(self, message: dict) -> None:
        if not self.process or self.process.poll() is not None or self.process.stdin is None:
            raise RuntimeError("TinyLM worker is not running")
        self.process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def start(self, *, timeout: float = 45, cancel: threading.Event | None = None) -> dict:
        with self.lock:
            if self.ready:
                return self.load_metrics
            for path, label in ((self.python, "TinyLM Python runtime"),
                                (self.checkpoint, "TinyLM checkpoint"),
                                (self.manifest, "TinyLM manifest")):
                if not path.is_file():
                    raise FileNotFoundError(f"{label} is missing: {path}")
            self.events = queue.Queue()
            self.load_metrics = {}
            self.process = subprocess.Popen(
                [str(self.python), "-B", "-u", "-m", "experiments.tinylm.src.desktop_worker",
                 "--checkpoint", str(self.checkpoint), "--manifest", str(self.manifest)],
                cwd=PROJECT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, encoding="utf-8", errors="replace", bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"},
            )
            self.reader_thread = threading.Thread(target=self._read,
                                                  args=(self.process, self.events), daemon=True)
            self.reader_thread.start()
            deadline = time.monotonic() + timeout
            try:
                while time.monotonic() < deadline:
                    if cancel and cancel.is_set():
                        raise InterruptedError("TinyLM loading was cancelled")
                    try:
                        event = self.events.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if event.get("type") == "ready":
                        self.load_metrics = event
                        return event
                    if event.get("type") in ("error", "exit"):
                        raise RuntimeError(event.get("message", "TinyLM failed to load"))
                raise TimeoutError(f"TinyLM did not load within {timeout:g} seconds")
            except Exception:
                self.stop()
                raise

    def stream(self, messages: list[dict], sampling: dict, on_piece,
               cancel: threading.Event) -> dict:
        if not self.ready:
            raise RuntimeError("TinyLM is not loaded")
        if cancel.is_set():
            return {"response": "", "ttft_visible_seconds": None,
                    "wall_seconds": 0.0, "stopped": True}
        started, first = time.perf_counter(), None
        pieces: list[str] = []
        self._write({"type": "generate", "messages": messages, "sampling": sampling})
        stop_sent = False
        stop_deadline = None
        while True:
            if cancel.is_set() and not stop_sent:
                self._write({"type": "stop"})
                stop_sent = True
                stop_deadline = time.monotonic() + 5
            if stop_deadline and time.monotonic() > stop_deadline:
                self.stop()
                raise TimeoutError("TinyLM did not stop; its owned worker was terminated")
            try:
                event = self.events.get(timeout=0.05)
            except queue.Empty:
                continue
            kind = event.get("type")
            if kind == "piece":
                piece = event["text"]
                if first is None:
                    first = time.perf_counter() - started
                pieces.append(piece)
                on_piece(piece)
            elif kind == "done":
                return {"response": "".join(pieces), "ttft_visible_seconds": first,
                        "wall_seconds": time.perf_counter() - started,
                        "stopped": bool(event.get("stopped")), "usage": event}
            elif kind in ("error", "exit"):
                raise RuntimeError(event.get("message", "TinyLM worker failed"))

    def stop(self) -> None:
        with self.lock:
            process = self.process
            self.process = None
            self.load_metrics = {}
            if process is None:
                return
            if process.poll() is None:
                try:
                    if process.stdin:
                        process.stdin.write('{"type":"shutdown"}\n')
                        process.stdin.flush()
                    process.wait(timeout=3)
                except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
            for pipe in (process.stdin, process.stdout):
                if pipe:
                    pipe.close()
            if self.reader_thread:
                self.reader_thread.join(timeout=1)
                self.reader_thread = None
