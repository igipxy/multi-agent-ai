"""Build an immutable v0.10e corpus using the existing v0.10d tokenizer.

Only the rights-reviewed training work families are appended. Earlier validation
and test files remain byte-identical. New narrative holdouts stay in their own
frozen directory and are not packed into the foundation training stream.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from experiments.evolution.foundation_v10.src.corpus import ROOT, verify
from experiments.tinylm.src.prepare_data import pack_documents
from experiments.tinylm.src.tokenizer import SPECIAL_TOKENS, load_tokenizer
from .audit import BASE, OLD, rows
from .protocol import digest, verify_frozen

HERE = Path(__file__).resolve().parent
SPLITS = HERE / "datasets" / "letsread-work-splits-v4-20261020"
OUTPUT = ROOT / "datasets" / "local-v10e-letsread-v4-20261020"
REGISTRY = HERE / "sources_v10e.json"


def _source_registry(base_manifest: dict) -> str:
    previous = ROOT / base_manifest["source_registry_path"]
    sources = json.loads(previous.read_text(encoding="utf-8"))
    sources["letsread_indonesian_ccby_v10e"] = {
        "url": "https://www.letsreadasia.org/search/s?lId=6260074016145408&limit=20",
        "snapshot": "Public catalog and per-book preview JSON archived 2026-10-20 with SHA-256",
        "dataset_license": "No blanket corpus license; each admitted book individually states CC BY 4.0",
        "underlying_text_license": "Original and Indonesian preview metadata state CC BY 4.0; one conflicting CC BY 4.0 IGO book was quarantined",
        "provenance": "The Asia Foundation Let's Read public book previews; work-family ID, original author, named contributors, publisher, page boundaries and URLs are retained in frozen work records",
        "human_authorship": "Named original authors and source-listed Indonesian contributors; contributor role is unspecified for some translations and is not inferred",
        "redistribution_note": "Local research corpus. Credit each original creator, source-listed Indonesian contributor, publisher, title, source URL and license; review individual translation rights and distribution obligations before publishing data or weights"
    }
    encoded = (json.dumps(sources, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    if REGISTRY.exists():
        if REGISTRY.read_bytes() != encoded:
            raise ValueError("existing v0.10e source registry differs")
    else:
        REGISTRY.write_bytes(encoded)
    return REGISTRY.relative_to(ROOT).as_posix()


def build(output: Path = OUTPUT, splits: Path = SPLITS) -> dict:
    if output.exists() or output.with_name(output.name + ".pending").exists():
        raise FileExistsError("v0.10e output already exists; never overwrite")
    frozen = verify_frozen(splits)
    base = verify(BASE / "manifest.json")
    if frozen["baseline_manifest_sha256"] != digest(BASE / "manifest.json"):
        raise ValueError("frozen work split does not match baseline")
    if frozen["tokenizer_sha256"] != json.loads((OLD / "manifest.json").read_text(encoding="utf-8"))["tokenizer_sha256"]:
        raise ValueError("work split accounting tokenizer changed")
    registry_path = _source_registry(base)
    tokenizer = load_tokenizer(BASE / "tokenizer.json", 8192, base["tokenizer_sha256"])
    additions = list(rows(splits / "train.jsonl"))
    if len(additions) != frozen["splits"]["train"]["works"]:
        raise ValueError("training work count changed")
    new_texts = [r["text"] for r in additions]
    new_tokens = sum(len(tokenizer.encode(t, add_special_tokens=False).ids) + 1 for t in new_texts)
    if new_tokens != frozen["splits"]["train"]["v10d_tokenizer_tokens"]:
        raise ValueError("new-token accounting mismatch")
    stage = output.with_name(output.name + ".pending")
    stage.mkdir(parents=True)
    for name in ("tokenizer.json", "validation.jsonl", "test.jsonl",
                 "validation.bin", "validation_en.bin", "validation_id.bin",
                 "test.bin", "test_en.bin", "test_id.bin", "train_en.bin"):
        shutil.copy2(BASE / name, stage / name)
    with (stage / "train.jsonl").open("wb") as destination:
        with (BASE / "train.jsonl").open("rb") as original:
            shutil.copyfileobj(original, destination)
        for row in additions:
            # Preserve the original source record exactly in the new, versioned corpus.
            destination.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    new_bin = stage / "new_only.bin"
    pack_documents(new_texts, tokenizer, new_bin)
    new_bytes = new_bin.read_bytes()
    if len(new_bytes) != 2 * new_tokens:
        raise ValueError("packed new tokens have invalid length")
    for name in ("train.bin", "train_id.bin"):
        with (stage / name).open("wb") as destination:
            with (BASE / name).open("rb") as original:
                shutil.copyfileobj(original, destination)
            destination.write(new_bytes)
    new_bin.unlink()
    manifest = copy.deepcopy(base)
    manifest.update({"id": output.name, "source": "v10d_plus_letsread_work_level_narrative",
                     "source_registry_path": registry_path,
                     "source_registry_sha256": digest(REGISTRY),
                     "source_work_splits_path": splits.relative_to(ROOT).as_posix(),
                     "source_work_splits_manifest_sha256": digest(splits / "manifest.json"),
                     "new_training_unique_tokens": new_tokens,
                     "baseline_corpus_id": BASE.name,
                     "baseline_manifest_sha256": digest(BASE / "manifest.json"),
                     "training_started": False})
    manifest["sources"]["letsread_indonesian_ccby_v10e"] = json.loads(REGISTRY.read_text(encoding="utf-8"))["letsread_indonesian_ccby_v10e"]
    manifest["input_sha256"]["letsread_work_review"] = frozen["review_sha256"]
    manifest["input_sha256"]["letsread_train_split"] = digest(splits / "train.jsonl")
    manifest["split_method"] += "; added Let's Read works assigned by reviewed family to train or separate frozen narrative holdouts"
    manifest["split_document_sha256"]["train"].extend(r["text_sha256"] for r in additions)
    manifest["split_group_ids"]["train"] = sorted(set(manifest["split_group_ids"]["train"]) | {r["group_id"] for r in additions})
    manifest["split_jsonl_sha256"]["train"] = digest(stage / "train.jsonl")
    manifest["source_counts"]["letsread_indonesian_ccby_v10e"] = len(additions)
    for genre, count in Counter(r["genre"] for r in additions).items():
        manifest["genre_counts"][genre] = manifest["genre_counts"].get(genre, 0) + count
    manifest["language_stats"]["train"]["id"]["documents"] += len(additions)
    manifest["language_stats"]["train"]["id"]["characters"] += sum(len(r["text"]) for r in additions)
    manifest["language_stats"]["train"]["id"]["tokens"] += new_tokens
    manifest["unique_train_tokens"] += new_tokens
    for language in ("en", "id"):
        manifest["train_token_language_proportion"][language] = (
            manifest["language_stats"]["train"][language]["tokens"] / manifest["unique_train_tokens"])
    for key in ("train", "train_id"):
        entry = manifest["packed"][key]
        entry.update({"sha256": digest(stage / entry["path"]),
                      "tokens": (stage / entry["path"]).stat().st_size // 2,
                      "bytes": (stage / entry["path"]).stat().st_size,
                      "documents": entry["documents"] + len(additions)})
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    verify(stage / "manifest.json")
    os.replace(stage, output)
    verify(output / "manifest.json")
    return {"corpus_id": output.name, "baseline_tokens": base["unique_train_tokens"],
            "new_train_tokens": new_tokens, "total_tokens": manifest["unique_train_tokens"],
            "manifest_sha256": digest(output / "manifest.json"),
            "validation_unchanged": digest(output / "validation.jsonl") == digest(BASE / "validation.jsonl"),
            "test_unchanged": digest(output / "test.jsonl") == digest(BASE / "test.jsonl")}


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
