"""Create candidate future-training manifests without sampling or repeating data."""
from __future__ import annotations

import json
from pathlib import Path

from .acquire import atomic_json, sha256
from .audit import OLD, NEW, audit


def make() -> dict:
    measured = audit()
    variants = {}
    for label, folder in (("A_v10c", OLD), ("B_v10d", NEW)):
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        variants[label] = {
            "corpus_id": folder.name,
            "manifest_sha256": sha256(folder / "manifest.json"),
            "train_jsonl_sha256": sha256(folder / "train.jsonl"),
            "tokenizer_sha256": manifest["tokenizer_sha256"],
            "unique_tokens_with_own_tokenizer": manifest["unique_train_tokens"],
            "repeated_token_exposure": 0,
            "sampling": "once-through document stream; no replacement",
            "language_proportions_with_own_tokenizer": manifest["train_token_language_proportion"],
        }
    variants["A_v10c"]["eligible_for_training"] = True
    variants["B_v10d"]["eligible_for_training"] = False
    variants["B_v10d"]["quarantine_reason"] = "Azab transcription edition rights not verified; measurement only"
    variants["B_v10d"]["comparable_unique_tokens_with_v10c_tokenizer"] = measured[
        "v10d_train_tokens_under_frozen_v10c_tokenizer"]
    variants["B_v10d"]["genre_tokens_with_v10c_tokenizer"] = measured["train_genre_tokens"]
    result = {"status": "future_training_configuration_only; B quarantined", "variants": variants,
              "genre_balanced_variant": "not created: Indonesian narrative is still too small for a unique-data balanced stream",
              "warning": "Do not compare loss across different tokenizers without qualification; no model training run here."}
    return result


if __name__ == "__main__":
    path = Path(__file__).with_name("mixture_manifest-20261019.json")
    if path.exists(): raise FileExistsError(path)
    result = make()
    atomic_json(path, result)
    print(json.dumps(result, indent=2))
