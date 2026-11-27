"""Actual local TinyLM adapter checks, including checkpoint and cancellation."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import threading
import unittest

from desktop.tinylm_backend import (TINY_NAME, TINY_MANIFEST, TINY_PYTHON,
                                    TinyLMBackend, available_chat_models)


class TinyLMBackendTests(unittest.TestCase):
    def test_missing_checkpoint_and_manifest_are_clear(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "missing.pt"
            backend = TinyLMBackend(checkpoint=missing)
            with self.assertRaisesRegex(FileNotFoundError, "checkpoint"):
                backend.start()
            self.assertFalse(backend.ready)
            backend = TinyLMBackend(manifest=Path(folder) / "missing.json")
            with self.assertRaisesRegex(FileNotFoundError, "manifest"):
                backend.start()

    def test_real_checkpoint_stream_context_and_cancel(self):
        self.assertTrue(TINY_PYTHON.is_file(), "TinyLM CPU runtime must be installed")
        self.assertIn(TINY_NAME, available_chat_models())
        backend = TinyLMBackend()
        try:
            ready = backend.start(timeout=45)
            self.assertEqual(ready["parameter_count"], 937_472)
            self.assertEqual(ready["context_length"], 128)
            pieces: list[str] = []
            result = backend.stream([{"role": "user", "content": "Once upon a time"}],
                                    {"max_tokens": 16, "temperature": 0, "top_k": 0, "seed": 42},
                                    pieces.append, threading.Event())
            self.assertEqual("".join(pieces), result["response"])
            self.assertNotIn("\ufffd", result["response"])
            self.assertGreater(result["usage"]["generated_tokens"], 0)
            long_text = "The little boy found " * 300
            result = backend.stream([{"role": "user", "content": long_text}],
                                    {"max_tokens": 12, "temperature": 0, "top_k": 0},
                                    lambda _: None, threading.Event())
            self.assertGreater(result["usage"]["truncated_prompt_tokens"], 0)
            self.assertLessEqual(result["usage"]["prompt_tokens"], 116)
            cancel = threading.Event()
            received: list[str] = []
            def on_piece(piece: str) -> None:
                received.append(piece)
                cancel.set()
            result = backend.stream([{"role": "user", "content": "One morning"}],
                                    {"max_tokens": 100, "temperature": 0, "top_k": 0},
                                    on_piece, cancel)
            self.assertTrue(result["stopped"])
            self.assertLess(result["usage"]["generated_tokens"], 100)
        finally:
            backend.stop()
        self.assertFalse(backend.ready)
        try:
            self.assertEqual(backend.start(timeout=45)["context_length"], 128)
        finally:
            backend.stop()
        self.assertFalse(backend.ready)

    def test_incompatible_manifest_fails_without_leaking_worker(self):
        with tempfile.TemporaryDirectory() as folder:
            wrong = Path(folder) / "manifest.json"
            wrong.write_bytes(TINY_MANIFEST.read_bytes() + b" ")
            backend = TinyLMBackend(manifest=wrong)
            with self.assertRaisesRegex(RuntimeError, "failed|different|missing"):
                backend.start(timeout=45)
            self.assertFalse(backend.ready)


if __name__ == "__main__":
    unittest.main()
