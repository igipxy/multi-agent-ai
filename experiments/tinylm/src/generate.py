"""Offline autoregressive TinyLM generation from a matching local checkpoint."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .config import ModelConfig
from .data import load_manifest
from .model import TinyLM
from .tokenizer import SPECIAL_TOKENS, file_sha256, load_tokenizer
from .utils import ROOT


@dataclass
class LoadedModel:
    model: TinyLM
    tokenizer: object
    manifest: dict
    load_seconds: float
    checkpoint_bytes: int


def load_trained(checkpoint_path: Path, manifest_path: Path, *,
                 allow_new_dataset_for_evaluation: bool = False) -> LoadedModel:
    started = time.perf_counter()
    state = load_checkpoint(checkpoint_path)
    config = ModelConfig(**state["config"]["model"])
    manifest = load_manifest(manifest_path, config.vocab_size)
    identity = state["dataset_identity"]
    if (identity["manifest_sha256"] != file_sha256(manifest_path)
            and not allow_new_dataset_for_evaluation):
        raise ValueError("Checkpoint was trained against a different dataset manifest")
    if identity["tokenizer_sha256"] != manifest["tokenizer_sha256"]:
        raise ValueError("Checkpoint tokenizer hash mismatch")
    tokenizer = load_tokenizer(manifest_path.parent / manifest["tokenizer_path"],
                               config.vocab_size, identity["tokenizer_sha256"])
    model = TinyLM(config).cpu()
    model.load_state_dict(state["model"])
    model.eval()
    return LoadedModel(model, tokenizer, manifest,
                       time.perf_counter() - started, checkpoint_path.stat().st_size)


def generate_text(loaded: LoadedModel, prompt: str, *, max_new_tokens: int = 40,
                  temperature: float = 1.0, top_k: int | None = 40,
                  greedy: bool = False, seed: int = 2026,
                  stop_on_eod: bool = True) -> dict:
    ids = loaded.tokenizer.encode(prompt, add_special_tokens=False).ids
    if not ids:
        ids = [loaded.tokenizer.token_to_id(SPECIAL_TOKENS[0])]
    if len(ids) > loaded.model.config.context_length:
        raise ValueError(f"Prompt has {len(ids)} tokens; context is {loaded.model.config.context_length}")
    torch.manual_seed(seed)
    x = torch.tensor([ids], dtype=torch.long)
    stop_ids = ({loaded.tokenizer.token_to_id(SPECIAL_TOKENS[0])} if stop_on_eod else None)
    start = time.perf_counter()
    with torch.no_grad():
        output = loaded.model.generate(x, max_new_tokens, temperature=temperature,
                                       top_k=top_k, greedy=greedy, stop_ids=stop_ids)
    seconds = time.perf_counter() - start
    generated = output[0, len(ids):].tolist()
    return {"prompt": prompt, "prompt_tokens": len(ids), "generated_ids": generated,
            "generated_text": loaded.tokenizer.decode(generated, skip_special_tokens=False),
            "generated_tokens": len(generated), "seconds": seconds,
            "tokens_per_second": len(generated) / seconds if seconds else None,
            "greedy": greedy, "temperature": temperature, "top_k": top_k, "seed": seed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-stop-on-eod", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    loaded = load_trained(args.checkpoint.resolve(), args.manifest.resolve())
    result = generate_text(loaded, args.prompt, max_new_tokens=args.max_new_tokens,
                           temperature=args.temperature, top_k=args.top_k,
                           greedy=args.greedy, seed=args.seed,
                           stop_on_eod=not args.no_stop_on_eod)
    print(result["generated_text"])
    print(json.dumps({key: value for key, value in result.items() if key != "generated_ids"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
