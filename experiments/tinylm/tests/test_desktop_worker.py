"""Streaming UTF-8 and context-boundary tests using the real trained tokenizer."""

from __future__ import annotations

import unittest

from src.desktop_worker import ByteStreamDecoder, generate, prompt_ids
from src.generate import load_trained
from src.utils import ROOT


class DesktopWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loaded = load_trained(
            ROOT / "results" / "runs" / "alice-smoke-audit-20261012" / "step_000060.pt",
            ROOT / "data" / "processed" / "alice-v1" / "manifest.json")

    def test_incremental_unicode_and_invalid_bytes(self):
        tokenizer = self.loaded.tokenizer
        sample = "Halo, dunia! \u65e5\u672c\u8a9e \U0001f408\n"
        decoder = ByteStreamDecoder(tokenizer)
        ids = tokenizer.encode(sample, add_special_tokens=False).ids
        text = "".join(decoder.add(token) for token in ids) + decoder.finish()
        self.assertEqual(text, sample)
        # A lone invalid UTF-8 byte must not appear as a replacement glyph.
        invalid = next(i for i in range(tokenizer.get_vocab_size())
                       if tokenizer.id_to_token(i) == "Ã")
        decoder = ByteStreamDecoder(tokenizer)
        self.assertEqual(decoder.add(invalid) + decoder.finish(), "")

    def test_context_and_output_limit(self):
        ids, removed = prompt_ids(self.loaded,
                                  [{"role": "user", "content": "hello " * 400}], 32)
        self.assertEqual(len(ids), 96)
        self.assertGreater(removed, 0)
        import threading
        with self.assertRaisesRegex(ValueError, "output limit"):
            generate(self.loaded, [{"role": "user", "content": "Hi"}],
                     {"max_tokens": 128}, threading.Event(), lambda _: None)


if __name__ == "__main__":
    unittest.main()
