"""Focused regressions for the independent bilingual experiment."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.checkpoint import load_checkpoint
from src.evaluate_v03 import CASES, score
from src.prepare_data import prepare
from src.prepare_v03 import Paragraphs, near_duplicate
from src.tokenizer import load_tokenizer, roundtrip
from src.train import train
from src.utils import ROOT


class V03Tests(unittest.TestCase):
    def test_frozen_diagnostic_covers_languages_and_levels(self):
        self.assertEqual(len(CASES), 24)
        self.assertEqual({row[0] for row in CASES}, {"B", "C", "D"})
        self.assertEqual({row[1] for row in CASES}, {"en", "id"})
        self.assertEqual(len({row[2] for row in CASES}), len(CASES))

    def test_scorer_rejects_blank_and_negated_answers(self):
        self.assertFalse(score("", "blue"))
        self.assertFalse(score("not blue", "blue"))
        self.assertFalse(score("a blueish object", "blue"))
        self.assertTrue(score("Blue.", "blue"))
        self.assertTrue(score("Tidak diketahui.", "tidak diketahui"))

    def test_paragraph_extraction_skips_tables_and_superscripts(self):
        parser = Paragraphs()
        parser.feed("<p>Here is an ordinary paragraph with enough text for extraction.</p>"
                    "<table><tr><td><p>This table has text that must be ignored.</p></td></tr></table>"
                    "<p>Ini adalah kalimat bahasa Indonesia yang cukup panjang.</p>")
        self.assertEqual(len(parser.paragraphs), 2)

    def test_near_duplicate_filter(self):
        previous: list[set[str]] = []
        self.assertFalse(near_duplicate("one two three four five six seven eight nine ten", previous))
        self.assertTrue(near_duplicate("one two three four five six seven eight nine ten", previous))
        self.assertFalse(near_duplicate("red blue green yellow black white pink orange brown gray", previous))

    def test_prepared_corpus_split_and_tokenizer_if_available(self):
        root = ROOT / "data" / "processed" / "v03_miracl_20190201_20261012_c"
        manifest_path = root / "manifest.json"
        if not manifest_path.exists():
            self.skipTest("V0.3 bounded corpus has not yet been prepared")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["vocab_size"], 8192)
        tokenizer = load_tokenizer(root / manifest["tokenizer_path"], 8192,
                                   manifest["tokenizer_sha256"])
        for phrase in ("Hello, world!", "Halo, dunia!", "Saya makan nasi.\n", "é 😊 空"):
            self.assertEqual(roundtrip(tokenizer, phrase), phrase)
        hashes = manifest["split_document_sha256"]
        self.assertFalse(set(hashes["train"]) & set(hashes["validation"]))
        self.assertFalse(set(hashes["train"]) & set(hashes["test"]))
        self.assertFalse(set(hashes["validation"]) & set(hashes["test"]))
        revisions = manifest["split_revisions"]
        self.assertTrue(all(row["snapshot_timestamp"] < "2020-01-01"
                            for rows in revisions.values() for row in rows))
        qids = [{row["qid"] for row in rows if row["qid"]} for rows in revisions.values()]
        self.assertFalse(qids[0] & qids[1])
        self.assertFalse(qids[0] & qids[2])
        self.assertFalse(qids[1] & qids[2])
        article_ids = [{(row["language"], row["pageid"]) for row in rows}
                       for rows in revisions.values()]
        self.assertFalse(article_ids[0] & article_ids[1])
        self.assertFalse(article_ids[0] & article_ids[2])
        self.assertFalse(article_ids[1] & article_ids[2])

    def test_one_pass_shuffle_is_reproducible_and_unique(self):
        a = np.arange(0, 256 * 40, 256, dtype=np.int64)
        b = a.copy()
        np.random.default_rng(2026).shuffle(a)
        np.random.default_rng(2026).shuffle(b)
        self.assertEqual(a.tolist(), b.tolist())
        self.assertEqual(len(set(a.tolist())), 40)

    def test_one_pass_resume_matches_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "small.yaml"
            config.write_text("""name: v03-test
model: {vocab_size: 512, n_layers: 1, d_model: 32, n_heads: 4, d_ff: 64, context_length: 16}
training: {seed: 7, threads: 2, batch_size: 2, gradient_accumulation: 1, max_steps: 4,
  learning_rate: 0.001, min_lr_ratio: 0.1, warmup_steps: 1, grad_clip: 1.0,
  eval_interval: 2, save_interval: 2}
""", encoding="utf-8")
            manifest = prepare("synthetic", config, root / "dataset", seed=7, synthetic_count=50)
            with patch("src.train.ROOT", root):
                full = train(config, manifest, run_name="full", stop_step=4,
                             max_wall_seconds=60, sampling="one_pass")
                partial = train(config, manifest, run_name="split", stop_step=2,
                                max_wall_seconds=60, sampling="one_pass")
                resumed = train(config, manifest, resume=Path(partial["checkpoint"]),
                                stop_step=4, max_wall_seconds=60, sampling="one_pass")
            left = load_checkpoint(Path(full["checkpoint"]))["model"]
            right = load_checkpoint(Path(resumed["checkpoint"]))["model"]
            self.assertTrue(all(torch.equal(left[key], right[key]) for key in left))


if __name__ == "__main__":
    unittest.main()
