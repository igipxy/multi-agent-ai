"""Frozen, rule-labelled bilingual context questions for the v0.4 experiment.

All words and sentence patterns below are human authored in this repository. No
model or external dataset is used to generate examples or labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from .tokenizer import file_sha256
from .utils import atomic_json

COLORS = [("red", "merah"), ("blue", "biru"), ("green", "hijau"),
          ("yellow", "kuning"), ("black", "hitam"), ("white", "putih")]
OBJECTS = [("cup", "cangkir"), ("bag", "tas"), ("book", "buku"),
           ("hat", "topi"), ("box", "kotak"), ("shoe", "sepatu")]
NAMES = ["Ari", "Bima", "Citra", "Dewi", "Eka", "Fajar", "Gita", "Hana",
         "Iwan", "Joko", "Kiki", "Lina"]
UNSEEN_NAMES = ["Maya", "Nino", "Omar", "Putri"]
SENTENCES = {
    "en": ["{name} has a {color} {object}.", "The {object} of {name} is {color}.",
           "{name} carries a {color} {object}.", "A {color} {object} belongs to {name}."],
    "id": ["{name} memiliki {object} {color}.", "{object} milik {name} berwarna {color}.",
           "{name} membawa {object} {color}.", "Sebuah {object} {color} adalah milik {name}."],
}
QUESTIONS = {
    "en": ["What color is the {object}?", "Who owns the {object}?", "What color is the {object}?"],
    "id": ["Apa warna {object} itu?", "Siapa pemilik {object} itu?", "Apa warna {object} itu?"],
}
SPLITS = {"train": 1200, "validation": 64, "test_id": 64,
          "test_combinations": 64, "test_templates": 64, "test_names": 64}


def prompt(row: dict) -> str:
    return f"<|user|>Context: {row['context']}\nQuestion: {row['question']}\nAnswer:<|assistant|>"


def _case(rng: random.Random, split: str, lang: str, task: int) -> dict:
    unseen = split == "test_names"
    names = UNSEEN_NAMES if unseen else NAMES
    name1, name2 = rng.sample(names, 2)
    object1, object2 = rng.sample(range(6), 2)
    if split == "test_combinations":
        color1 = object1  # This object/color pair is absent from every training example.
        color2 = rng.choice([i for i in range(6) if i != object2])
    else:
        color1 = rng.choice([i for i in range(6) if i != object1])
        color2 = rng.choice([i for i in range(6) if i != object2])
    template = rng.choice([2, 3] if split == "test_templates" else [0, 1])
    side = rng.randrange(2)
    facts = [(name1, object1, color1), (name2, object2, color2)]
    scenario = sorted(f"{n}:{o}:{c}" for n, o, c in facts)
    if side:
        facts.reverse()
    parts = [SENTENCES[lang][template].format(name=n, object=OBJECTS[o][lang == "id"],
                                               color=COLORS[c][lang == "id"]) for n, o, c in facts]
    target = rng.randrange(2)
    name, obj, col = facts[target]
    if task == 2:
        # Query an absent object. It cannot be answered by merely copying a color.
        absent = rng.choice([o for o in range(6) if o not in (object1, object2)])
        answer = "unknown" if lang == "en" else "tidak diketahui"
        query_obj = absent
    else:
        query_obj = obj
        answer = COLORS[col][lang == "id"] if task == 0 else name
    return {"split": split, "language": lang, "task": ["color", "owner", "missing"][task],
            "context": " ".join(parts),
            "question": QUESTIONS[lang][task].format(object=OBJECTS[query_obj][lang == "id"]),
            "answer": answer, "target_object": OBJECTS[obj][0],
            "target_color": COLORS[col][0], "template": template,
            "scenario": scenario,
            "heldout_pair": bool(col == obj) if task != 2 else False}


def build(output: Path, *, seed: int = 404) -> dict:
    if output.exists():
        raise FileExistsError(f"Frozen dataset already exists: {output}")
    output.mkdir(parents=True)
    rng = random.Random(seed)
    seen: set[str] = set()
    seen_scenarios: set[tuple[str, ...]] = set()
    manifest = {"seed": seed, "format": "Context / Question / Answer, with existing role tokens",
                "generation": "Human-authored templates plus deterministic Python factual rules; no AI text",
                "reserved_pairs": [(OBJECTS[i][0], COLORS[i][0]) for i in range(6)], "splits": {}}
    for split, count in SPLITS.items():
        rows = []
        attempts = 0
        while len(rows) < count:
            attempts += 1
            if attempts > count * 100:
                raise RuntimeError(f"Could not construct unique {split} cases")
            # Every split is bilingual and balanced across three tasks.
            index = len(rows)
            row = _case(rng, split, ["en", "id"][index % 2], (index // 2) % 3)
            # Reserve the entire passage, not just its passage/question pair.
            # Different questions about the same facts would leak test context.
            key = hashlib.sha256(row["context"].encode()).hexdigest()
            scenario = tuple(row["scenario"])
            if key in seen or scenario in seen_scenarios:
                continue
            seen.add(key)
            seen_scenarios.add(scenario)
            rows.append(row)
        path = output / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        manifest["splits"][split] = {"path": path.name, "count": len(rows),
                                     "sha256": file_sha256(path),
                                     "languages": {l: sum(r["language"] == l for r in rows) for l in ("en", "id")}}
    atomic_json(output / "manifest.json", manifest)
    return manifest


def load_split(folder: Path, split: str) -> list[dict]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["splits"][split]
    path = folder / entry["path"]
    if file_sha256(path) != entry["sha256"]:
        raise ValueError(f"Frozen {split} hash mismatch")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.output), indent=2))


if __name__ == "__main__":
    main()
