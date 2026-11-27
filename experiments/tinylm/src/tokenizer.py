"""Train a new byte-level BPE tokenizer from training documents only."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


SPECIAL_TOKENS = ("<|endofdoc|>", "<|system|>", "<|user|>", "<|assistant|>")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def train_tokenizer(documents: Iterable[str], output: Path, vocab_size: int) -> Tokenizer:
    if vocab_size < 256 + len(SPECIAL_TOKENS):
        raise ValueError("Byte-level BPE needs at least 256 byte tokens plus specials")
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=1,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=list(SPECIAL_TOKENS), show_progress=False)
    tokenizer.train_from_iterator(documents, trainer=trainer)
    actual = tokenizer.get_vocab_size()
    if actual != vocab_size:
        raise ValueError(f"Tokenizer trained only {actual}/{vocab_size} tokens; add more diverse training text")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite tokenizer: {output}")
    tokenizer.save(str(output))
    return tokenizer


def load_tokenizer(path: Path, expected_vocab_size: int | None = None,
                   expected_sha256: str | None = None) -> Tokenizer:
    if not path.is_file():
        raise FileNotFoundError(f"Tokenizer file is missing: {path}")
    if expected_sha256 and file_sha256(path) != expected_sha256:
        raise ValueError("Tokenizer hash does not match checkpoint or dataset")
    tokenizer = Tokenizer.from_file(str(path))
    if expected_vocab_size is not None and tokenizer.get_vocab_size() != expected_vocab_size:
        raise ValueError("Tokenizer vocabulary does not match model vocabulary")
    for token in SPECIAL_TOKENS:
        if tokenizer.token_to_id(token) is None:
            raise ValueError(f"Tokenizer lacks special token {token}")
    return tokenizer


def roundtrip(tokenizer: Tokenizer, text: str) -> str:
    return tokenizer.decode(tokenizer.encode(text, add_special_tokens=False).ids,
                            skip_special_tokens=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="UTF-8 training documents, one per line")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, required=True)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as handle:
        tokenizer = train_tokenizer((line.rstrip("\n") for line in handle), args.output, args.vocab_size)
    print(f"vocab={tokenizer.get_vocab_size()} sha256={file_sha256(args.output)}")


if __name__ == "__main__":
    main()
