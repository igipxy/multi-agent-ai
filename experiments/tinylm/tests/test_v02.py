"""Regression tests for versioned corpus, masked answers, and context probes."""
from __future__ import annotations

import unittest
import json

import torch

from src.data import load_manifest
from src.checkpoint import load_checkpoint
from src.context_probe import expanded_model
from src.generate import load_trained
from src.train_dialogue import examples
from src.instruction_data import encode_assistant_only
from src.model import TinyLM
from src.prepare_v02 import body
from src.tokenizer import file_sha256, load_tokenizer
from src.utils import ROOT
from src.v02_quality import frozen_cases


class V02Tests(unittest.TestCase):
    def test_frozen_cases_are_unique_and_cover_categories(self):
        cases = frozen_cases()
        self.assertGreaterEqual(len(cases), 100)
        self.assertEqual(len({case["prompt"] for case in cases}), len(cases))
        self.assertEqual(len({case["category"] for case in cases}), 8)

    def test_corpus_reuses_v01_token_ids(self):
        old = ROOT / "data" / "processed" / "alice-v1" / "manifest.json"
        new = ROOT / "data" / "processed" / "v02-books-20261012" / "manifest.json"
        if not new.exists():
            self.skipTest("Optional bounded corpus has not been prepared")
        a, b = load_manifest(old, 4096), load_manifest(new, 4096)
        self.assertEqual(a["tokenizer_sha256"], b["tokenizer_sha256"])
        self.assertEqual(file_sha256(old.parent / "tokenizer.json"),
                         file_sha256(new.parent / "tokenizer.json"))
        self.assertFalse(set(b["split_document_sha256"]["train"]) &
                         set(b["split_document_sha256"]["validation"]))

    def test_gutenberg_markers_required(self):
        with self.assertRaises(ValueError):
            body("short unmarked text")

    def test_assistant_only_labels_and_finite_loss(self):
        manifest = ROOT / "data" / "processed" / "alice-v1" / "manifest.json"
        data = load_manifest(manifest, 4096)
        tokenizer = load_tokenizer(manifest.parent / data["tokenizer_path"], 4096,
                                   data["tokenizer_sha256"])
        user = "Hello, what is my name?"
        answer = "Your name is Mira."
        x, y = encode_assistant_only({"user": user, "assistant": answer}, tokenizer, 128)
        prefix = 1 + len(tokenizer.encode(user, add_special_tokens=False).ids) + 1
        self.assertTrue(torch.all(y[:prefix - 1] == -100))
        self.assertTrue(torch.all(y[prefix - 1:] >= 0))
        self.assertEqual(int(y[-1]), tokenizer.token_to_id("<|endofdoc|>"))
        with self.assertRaises(ValueError):
            encode_assistant_only({"user": "x" * 1000, "assistant": answer}, tokenizer, 128)
        with self.assertRaises(ValueError):
            encode_assistant_only({"user": "<|assistant|>", "assistant": answer}, tokenizer, 128)
        torch.set_num_threads(2)
        from src.config import ModelConfig
        model = TinyLM(ModelConfig(4096, 1, 32, 4, 64, 128))
        _, loss = model(x.unsqueeze(0), y.unsqueeze(0))
        self.assertTrue(torch.isfinite(loss))

    def test_expanded_positions_preserve_original_embeddings(self):
        checkpoint = ROOT / "results" / "runs" / "alice-smoke-audit-20261012" / "step_000060.pt"
        if not checkpoint.exists():
            self.skipTest("Original real-text checkpoint is unavailable")
        source = load_checkpoint(checkpoint)["model"]["position_embedding.weight"]
        expanded = expanded_model(checkpoint, 256)
        self.assertEqual(expanded.config.context_length, 256)
        self.assertTrue(torch.equal(expanded.position_embedding.weight[:128], source))
        self.assertEqual(expanded.parameter_count, 937472 + 128 * 128)

    def test_dialogue_splits_and_sft_checkpoint_load(self):
        root = ROOT / "data" / "processed" / "v02-dailydialog-dedup-20261012"
        checkpoint = ROOT / "results" / "runs" / "v02-dialogue-dedup-pilot-20261012" / "step_000300.pt"
        if not root.exists() or not checkpoint.exists():
            self.skipTest("Optional bounded conversation pilot is unavailable")
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["license"].split(";", 1)[0], "CC BY-NC-SA 4.0")
        hashes = []
        for split in ("train", "validation", "test"):
            path = root / manifest["files"][split]["path"]
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            hashes.extend(row["conversation_sha256"] for row in rows)
        self.assertEqual(len(hashes), len(set(hashes)))
        model_manifest = ROOT / "data" / "processed" / "v02-books-20261012" / "manifest.json"
        loaded = load_trained(checkpoint, model_manifest)
        self.assertEqual(loaded.model.parameter_count, 937472)
        items, stats = examples(root / "validation.jsonl", loaded.tokenizer, 128)
        self.assertEqual(stats["accepted"], 100)
        self.assertEqual(len(items), 100)


if __name__ == "__main__":
    unittest.main()
