"""Reconstruct per-language task tokens and classify replay-window provenance."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .common import ROOT, write_json
from .dataset_verifier import read_split
from .student_adapter import encode_rows, load_tokenizer, open_tokens, validate_checkpoint
from .v08_sampler import plan


def audit(identifier: str) -> Path:
    folder = ROOT / "experiments" / identifier
    settings = json.loads((folder / "arm_a" / "settings.json").read_text(encoding="utf-8"))
    source = Path(ROOT / "../tinylm/results/runs/v03-miracl-5m-20261012/step_000403.pt").resolve()
    foundation = Path(ROOT / "../tinylm/data/processed/v03_miracl_20190201_20261012_c/manifest.json").resolve()
    checked = validate_checkpoint(source, foundation)
    manifest, config = checked["manifest"], checked["config"]
    tokenizer = load_tokenizer(foundation.parent / manifest["tokenizer_path"],
                               config.vocab_size, manifest["tokenizer_sha256"])
    rows = read_split(ROOT / "datasets" / "generated" / identifier, "train")
    encoded = encode_rows(rows, tokenizer, config.context_length)
    schedule = plan(rows, int(settings["steps"]), int(settings["seed"]))
    stream = open_tokens(foundation, manifest, "train")
    en_bytes = open_tokens(foundation, manifest, "train_en").tobytes()
    id_bytes = open_tokens(foundation, manifest, "train_id").tobytes()
    rng = np.random.default_rng(int(settings["seed"]) + 10000)
    task = {"en": 0, "id": 0}
    supervised = {"en": 0, "id": 0}
    replay = {"en": 0, "id": 0, "ambiguous_or_boundary": 0}
    windows = {"en": 0, "id": 0, "ambiguous_or_boundary": 0}
    for item in schedule:
        count = 0
        for index in item["indexes"]:
            language = rows[index]["language"]
            tokens, labels = encoded[index]
            size = len(tokens)
            count += size
            task[language] += size
            supervised[language] += int((labels != -100).sum())
        remaining = max(1, round(count * .25 / .75))
        while remaining:
            length = min(remaining, config.context_length)
            offset = int(rng.integers(0, len(stream) - length - 1))
            # A 16-token prefix is a provenance signature, not a proof that
            # an entire replay window stays inside one source document.
            prefix = np.asarray(stream[offset:offset + min(16, length)], dtype=np.uint16).tobytes()
            en, ind = en_bytes.find(prefix) >= 0, id_bytes.find(prefix) >= 0
            language = "en" if en and not ind else "id" if ind and not en else "ambiguous_or_boundary"
            replay[language] += length
            windows[language] += 1
            remaining -= length
    result = {"task_input_tokens": task, "task_supervised_answer_tokens": supervised,
              "replay_input_tokens_by_prefix_provenance": replay, "replay_windows": windows,
              "method": "Exact 16-token prefix match against frozen train_en/train_id streams; ambiguous and cross-document windows remain unassigned",
              "caveat": "A matched prefix cannot prove the entire replay window is monolingual."}
    path = folder / "language_token_audit.json"
    write_json(path, result)
    return path


if __name__ == "__main__":
    import sys
    print(audit(sys.argv[1]))
