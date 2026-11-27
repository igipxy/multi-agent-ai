"""Validate a future, locally supplied instruction corpus without training on it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .tokenizer import SPECIAL_TOKENS


REQUIRED = {"user", "assistant", "language", "source", "license"}


def validate_instruction_file(path: Path) -> dict[str, int]:
    """Read one JSON object at a time; reject missing provenance or empty turns."""
    counts: dict[str, int] = {}
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at line {number}: {error.msg}") from error
            if not isinstance(row, dict) or not REQUIRED.issubset(row):
                raise ValueError(f"Line {number} needs {sorted(REQUIRED)}")
            if any(not isinstance(row[key], str) or not row[key].strip() for key in REQUIRED):
                raise ValueError(f"Line {number} has an empty or non-text required field")
            if row["language"] not in {"en", "id", "mixed"}:
                raise ValueError(f"Line {number} has unsupported language code")
            counts[row["language"]] = counts.get(row["language"], 0) + 1
    if not counts:
        raise ValueError("Instruction corpus is empty")
    return counts


def encode_assistant_only(row: dict, tokenizer, context_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return next-token inputs/labels; -100 masks user and role-prefix loss.

    A licensed corpus is required before using this in a real training run.
    """
    if not {"user", "assistant"}.issubset(row):
        raise ValueError("Instruction row needs user and assistant")
    user, answer = row["user"], row["assistant"]
    if not isinstance(user, str) or not isinstance(answer, str) or not user.strip() or not answer.strip():
        raise ValueError("Instruction turns must be nonempty strings")
    if any(token in user or token in answer for token in SPECIAL_TOKENS):
        raise ValueError("Role tokens inside content are not allowed")
    user_ids = tokenizer.encode(user, add_special_tokens=False).ids
    answer_ids = tokenizer.encode(answer, add_special_tokens=False).ids
    prefix = [tokenizer.token_to_id("<|user|>")] + user_ids + [tokenizer.token_to_id("<|assistant|>")]
    ids = prefix + answer_ids + [tokenizer.token_to_id("<|endofdoc|>")]
    if len(ids) - 1 > context_length:
        raise ValueError(f"Instruction has {len(ids) - 1} prediction positions; context is {context_length}")
    x = torch.tensor(ids[:-1], dtype=torch.long)
    y = torch.tensor(ids[1:], dtype=torch.long)
    y[:len(prefix) - 1] = -100
    return x, y


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate_instruction_file(args.path), indent=2))


if __name__ == "__main__":
    main()
