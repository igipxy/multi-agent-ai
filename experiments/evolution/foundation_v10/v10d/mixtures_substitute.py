"""Record eligible corpus choices; do not sample, repeat, or train data."""
from __future__ import annotations

import json
from pathlib import Path

from .acquire import atomic_json, sha256
from .audit import OLD

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "datasets/local-v10d-djamin-scan-v2-20261019"


def make() -> dict:
    audit = json.loads((ROOT / "v10d/v10d-djamin-audit-v2-20261019.json").read_text(encoding="utf-8"))
    result = {}
    for name, folder in (("A_v10c_baseline", OLD), ("B_v10d_scan_narrative", NEW)):
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        result[name] = {"corpus_id": folder.name, "eligible_for_local_research": True,
                        "manifest_sha256": sha256(folder / "manifest.json"),
                        "train_sha256": sha256(folder / "train.jsonl"),
                        "tokenizer_sha256": manifest["tokenizer_sha256"],
                        "unique_train_tokens_own_tokenizer": manifest["unique_train_tokens"],
                        "language_proportions_own_tokenizer": manifest["train_token_language_proportion"],
                        "repeat_factor": 1, "sampling": "once-through document stream"}
    result["B_v10d_scan_narrative"].update({
        "unique_train_tokens_v10c_tokenizer": audit["v10d_train_tokens_under_frozen_v10c_tokenizer"],
        "genre_tokens_v10c_tokenizer": audit["train_genre_tokens"],
        "added_work": "Si Djamin dan Si Djohan (1918), seven sections",
        "limitation": "No independent Indonesian narrative validation/test work; historical spelling and unnamed Dutch source warrant review before redistribution"})
    return {"variants": result,
            "training_started": False,
            "model_selection_ready": False,
            "reason": "Corpus remains encyclopedia-heavy and lacks a separate Indonesian narrative holdout"}


if __name__ == "__main__":
    path = ROOT / "v10d/mixture_manifest-djamin-v2-20261019.json"
    if path.exists(): raise FileExistsError(path)
    result = make()
    atomic_json(path, result)
    print(json.dumps(result, indent=2))
