"""CPU-only correctness tests for TinyLM's model, tokenizer, data, and resume."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.checkpoint import load_checkpoint
from src.config import ModelConfig, load_config
from src.data import evaluate_loss, load_manifest, open_tokens, random_batch
from src.model import TinyLM
from src.generate import load_trained
from src.instruction_data import validate_instruction_file
from src.prepare_data import prepare, split_documents, synthetic_documents
from src.tokenizer import SPECIAL_TOKENS, file_sha256, load_tokenizer, roundtrip, train_tokenizer
from src.train import train
from src.utils import ROOT


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.config = ModelConfig(512, 2, 32, 4, 64, 16)

    def test_configurations_initialize_and_have_expected_scale(self):
        expected = {"tiny_1m": (900_000, 1_000_000),
                    "tiny_5m": (5_000_000, 5_500_000),
                    "tiny_10m": (9_500_000, 10_500_000)}
        for stem, (low, high) in expected.items():
            _, config, _ = load_config(ROOT / "configs" / f"{stem}.yaml")
            model = TinyLM(config)
            self.assertTrue(low <= model.parameter_count <= high)
            self.assertIs(model.token_embedding.weight, model.lm_head.weight)
        with self.assertRaises(ValueError):
            ModelConfig(512, 1, 30, 4, 64, 16)

    def test_forward_backward_finite_and_updates(self):
        model = TinyLM(self.config)
        x = torch.randint(0, self.config.vocab_size, (2, 12))
        y = torch.randint(0, self.config.vocab_size, (2, 12))
        logits, loss = model(x, y)
        self.assertEqual(tuple(logits.shape), (2, 12, 512))
        self.assertTrue(torch.isfinite(loss))
        old = model.token_embedding.weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        loss.backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(old, model.token_embedding.weight))
        self.assertEqual(next(model.parameters()).device.type, "cpu")

    def test_future_tokens_cannot_change_past_logits(self):
        model = TinyLM(self.config).eval()
        a = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        b = torch.tensor([[1, 2, 3, 99, 100, 101]], dtype=torch.long)
        with torch.no_grad():
            past_a, _ = model(a)
            past_b, _ = model(b)
        self.assertTrue(torch.allclose(past_a[:, :3], past_b[:, :3], atol=1e-6))

    def test_generation_boundaries(self):
        model = TinyLM(self.config).eval()
        prompt = torch.tensor([[1, 2]], dtype=torch.long)
        out = model.generate(prompt, 5, greedy=True)
        self.assertEqual(tuple(out.shape), (1, 7))
        self.assertTrue(torch.equal(out[:, :2], prompt))
        with self.assertRaises(ValueError):
            model.generate(torch.ones((1, 17), dtype=torch.long), 1)
        with self.assertRaises(ValueError):
            model(torch.ones((1, 17), dtype=torch.long))

    def test_evaluation_preserves_model_mode(self):
        model = TinyLM(self.config).eval()
        with tempfile.TemporaryDirectory() as temp:
            packed = Path(temp) / "stream.bin"
            np.arange(100, dtype="<u2").tofile(packed)
            tokens = np.memmap(packed, dtype="<u2", mode="r")
            loss, count = evaluate_loss(model, tokens, context=16, batch_size=2)
            self.assertTrue(np.isfinite(loss))
            self.assertGreater(count, 0)
            self.assertFalse(model.training)
            tokens._mmap.close()


class PipelineTests(unittest.TestCase):
    def test_unicode_roundtrip_specials_and_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tokenizer.json"
            tokenizer = train_tokenizer(synthetic_documents(50, 7), path, 512)
            loaded = load_tokenizer(path, 512, file_sha256(path))
            for sample in ("", "Halo, dunia!", "Pada suatu hari seekor kucing.",
                           "  spaces\tand\nnewlines  ", "naïve café 🐈", "punctuation!?—"):
                self.assertEqual(roundtrip(loaded, sample), sample)
            for special in SPECIAL_TOKENS:
                self.assertEqual(loaded.encode(special).ids, [loaded.token_to_id(special)])
            self.assertEqual(tokenizer.get_vocab_size(), loaded.get_vocab_size())
            with self.assertRaises(ValueError):
                load_tokenizer(path, 513)
            with self.assertRaises(ValueError):
                load_tokenizer(path, 512, "bad-hash")

    def test_document_split_and_deterministic_sampling(self):
        docs = synthetic_documents(50, 19)
        first = split_documents(docs, 2)
        self.assertEqual(first, split_documents(docs, 2))
        self.assertEqual(sum(len(part) for part in first.values()), 50)
        self.assertFalse(set(first["train"]) & set(first["validation"]))
        self.assertFalse(set(first["train"]) & set(first["test"]))
        with tempfile.TemporaryDirectory() as temp:
            packed = Path(temp) / "stream.bin"
            np.arange(100, dtype="<u2").tofile(packed)
            tokens = np.memmap(packed, dtype="<u2", mode="r")
            x1, y1 = random_batch(tokens, 3, 8, np.random.default_rng(3))
            x2, y2 = random_batch(tokens, 3, 8, np.random.default_rng(3))
            self.assertTrue(torch.equal(x1, x2))
            self.assertTrue(torch.equal(y1, y2))
            self.assertTrue(torch.equal(x1[:, 1:], y1[:, :-1]))
            tokens._mmap.close()  # Windows cannot remove a directory with an open mapping.

    def test_checkpoint_resume_matches_uninterrupted_cpu_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "small.yaml"
            config.write_text("""name: test
model: {vocab_size: 512, n_layers: 1, d_model: 32, n_heads: 4, d_ff: 64, context_length: 16}
training: {seed: 7, threads: 2, batch_size: 2, gradient_accumulation: 1, max_steps: 4,
  learning_rate: 0.001, min_lr_ratio: 0.1, warmup_steps: 1, grad_clip: 1.0,
  eval_interval: 2, save_interval: 2}
""", encoding="utf-8")
            manifest_path = prepare("synthetic", config, root / "dataset", seed=7, synthetic_count=50)
            manifest = load_manifest(manifest_path, 512)
            self.assertEqual(manifest["vocab_size"], 512)
            with patch("src.train.ROOT", root):
                full = train(config, manifest_path, run_name="full", stop_step=4, max_wall_seconds=60)
                partial = train(config, manifest_path, run_name="split", stop_step=2, max_wall_seconds=60)
                resumed = train(config, manifest_path, resume=Path(partial["checkpoint"]),
                                stop_step=4, max_wall_seconds=60)
            self.assertEqual(resumed["completed_step"], 4)
            self.assertTrue((root / "results" / "runs" / "split" /
                             "summary_step_000002.json").is_file())
            left = load_checkpoint(Path(full["checkpoint"]))["model"]
            right = load_checkpoint(Path(resumed["checkpoint"]))["model"]
            self.assertTrue(all(torch.equal(left[key], right[key]) for key in left))
            with self.assertRaises(ValueError):
                load_checkpoint(Path(full["checkpoint"]), dataset_identity={"wrong": True})
            with self.assertRaises(FileNotFoundError):
                load_checkpoint(root / "missing.pt")
            # A changed tokenizer file must never be silently paired with a checkpoint.
            tokenizer_path = manifest_path.parent / "tokenizer.json"
            tokenizer_path.write_bytes(tokenizer_path.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                load_trained(Path(full["checkpoint"]), manifest_path)

    def test_future_instruction_format_requires_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "instructions.jsonl"
            good = {"user": "Apa itu gravitasi?", "assistant": "Gaya tarik antar massa.",
                    "language": "id", "source": "locally authored", "license": "CC0"}
            path.write_text(json.dumps(good, ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertEqual(validate_instruction_file(path), {"id": 1})
            good.pop("license")
            path.write_text(json.dumps(good) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_instruction_file(path)


if __name__ == "__main__":
    unittest.main()
