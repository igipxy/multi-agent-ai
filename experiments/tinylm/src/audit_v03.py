"""Preserve v0.2 benchmark while diagnosing its format, decoding, and scoring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .generate import generate_text, load_trained
from .v02_quality import correct, frozen_cases
from .utils import atomic_json

EASY = [
    {"category": "completion_en", "prompt": "The cat is", "expected": None},
    {"category": "completion_id", "prompt": "Kucing itu", "expected": None},
    {"category": "greeting_en", "prompt": "<|user|>Hello!<|assistant|>", "expected": "hello"},
    {"category": "greeting_id", "prompt": "<|user|>Halo!<|assistant|>", "expected": "halo"},
    {"category": "context_en", "prompt": "Ari has a blue cup. What color is the cup? Answer:", "expected": "blue"},
    {"category": "context_id", "prompt": "Ari memiliki gelas biru. Apa warna gelas itu? Jawaban:", "expected": "biru"},
    {"category": "unknown_en", "prompt": "Ari has a cup. What color is it? Answer:", "expected": "unknown"},
]


def audit(checkpoint: Path, manifest: Path, old_results: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(8)
    loaded = load_trained(checkpoint, manifest)
    earlier = json.loads(old_results.read_text(encoding="utf-8"))
    raw = [row["raw_output"] for row in earlier["cases"]]
    lengths = [len(loaded.tokenizer.encode(case["prompt"], add_special_tokens=False).ids)
               for case in frozen_cases()]
    easy = []
    for case in EASY:
        generated = generate_text(loaded, case["prompt"], max_new_tokens=32,
                                  greedy=True, stop_on_eod=True)
        easy.append({**case, "raw_output": generated["generated_text"],
                     "generated_ids": generated["generated_ids"],
                     "correct_automatic": correct(generated["generated_text"], case["expected"])
                     if case["expected"] else None})
    special_ids = {name: loaded.tokenizer.token_to_id(name)
                   for name in ("<|endofdoc|>", "<|user|>", "<|assistant|>")}
    result = {"checkpoint": str(checkpoint.resolve()),
              "existing_benchmark_unchanged": True,
              "existing_settings": earlier["settings"],
              "prompt_token_length_min": min(lengths), "prompt_token_length_max": max(lengths),
              "prompts_exceed_context": sum(length > loaded.model.config.context_length for length in lengths),
              "existing_outputs_with_replacement_character": sum("\ufffd" in text for text in raw),
              "existing_outputs_with_endofdoc_literal": sum("<|endofdoc|>" in text for text in raw),
              "existing_outputs_whitespace_only": sum(not text.strip() for text in raw),
              "special_ids": special_ids,
              "decode_roundtrip_example": loaded.tokenizer.decode(
                  loaded.tokenizer.encode("Halo, dunia!", add_special_tokens=False).ids,
                  skip_special_tokens=False),
              "scorer_probes": {"rejects_negated_answer": not correct("not blue", "blue"),
                                "accepts_exact_answer": correct("Blue.", "blue")},
              "easy_diagnostics": easy,
              "interpretation": "Truncated UTF-8 byte sequences can yield replacement characters; the existing role-wrapped probe duplicates text labels; stopping on endofdoc and 32-token output are tested separately. The model may still fail genuinely."}
    atomic_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--old-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.checkpoint, args.manifest, args.old_results, args.output)
    print(json.dumps({key: result[key] for key in ("prompt_token_length_min", "prompt_token_length_max",
                       "prompts_exceed_context", "existing_outputs_with_replacement_character",
                       "existing_outputs_with_endofdoc_literal", "existing_outputs_whitespace_only",
                       "scorer_probes")}, indent=2))


if __name__ == "__main__":
    main()
