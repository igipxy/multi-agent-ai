from __future__ import annotations

from pathlib import Path

import pytest

from experiments.evolution.foundation_v10.src.corpus import ROOT
from experiments.evolution.foundation_v10.src.inference import load_study_checkpoint
from experiments.tinylm.src.generate import generate_text


def test_study_checkpoint_generation_and_tokenizer_compatibility() -> None:
    checkpoint = (ROOT / "checkpoints/v10-foundation-20261019-b-probe-smoke-5m/step_000024.pt")
    manifest = ROOT / "datasets/local-b-probe-20261019/manifest.json"
    if not checkpoint.exists():
        pytest.skip("Versioned live smoke checkpoint not present")
    loaded = load_study_checkpoint(checkpoint, manifest)
    result = generate_text(loaded, "Pada pagi hari", greedy=True, max_new_tokens=4)
    assert 0 <= result["generated_tokens"] <= 4
    assert result["prompt_tokens"] < loaded.model.config.context_length
    with pytest.raises(ValueError, match="another corpus"):
        load_study_checkpoint(checkpoint, ROOT / "datasets/local-a/manifest.json")
