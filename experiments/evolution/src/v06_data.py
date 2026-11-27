"""Frozen bilingual color-retrieval curriculum with paired counterfactuals."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from .common import sha256, text_hash, utc_now, write_json
from .dataset_generator import COLORS, NAMES, OBJECTS, UNSEEN_NAMES

SPLITS = ("train", "validation", "test_id", "test_combos", "test_names",
          "test_templates", "test_distractor", "confirmation")
EVALUATION = SPLITS[1:]
TRAIN_TEMPLATES = (0, 1, 2)
TEST_TEMPLATE = 3


def render(facts: dict, language: str, level: int, template: int,
           *, missing: bool = False) -> tuple[str, str, str]:
    if language not in {"en", "id"} or level not in (1, 2, 3, 4) or template not in range(4):
        raise ValueError("Unsupported curriculum rendering")
    local = 0 if language == "en" else 1
    person, other = facts["person"], facts["other"]
    obj, other_obj = OBJECTS[facts["object"]][local], OBJECTS[facts["other_object"]][local]
    color, other_color = COLORS[facts["color"]][local], COLORS[facts["other_color"]][local]
    if language == "en":
        single = (f"{person} says the {obj} is {color} beside {other}'s {other_obj}.",
                  f"Near {other}'s {other_obj}, {person} sees a {color} {obj}.",
                  f"{person} found a {obj} colored {color} next to {other}'s {other_obj}.",
                  f"By {other}'s {other_obj}, {person} points to a {obj}; it is {color}.")
        multi = (f"{person} has a {color} {obj}. {other} has a {other_color} {other_obj}.",
                 f"{other} owns a {other_color} {other_obj}. {person} owns a {color} {obj}.",
                 f"The {other_obj} of {other} is {other_color}; the {obj} of {person} is {color}.",
                 f"{other} carries a {other_color} {other_obj}, while {person} carries a {color} {obj}.")
        context = single[template] if level in (1, 2) else multi[template]
        question = (f"What color is the {obj} that {person} sees?" if level in (1, 2)
                    else f"What color is {person}'s {obj}?")
        if missing:
            question = f"How old is {person}?"
        answer = "unknown" if missing else color
    else:
        single = (f"{person} berkata {obj} itu berwarna {color} di dekat {other_obj} milik {other}.",
                  f"Di dekat {other_obj} milik {other}, {person} melihat {obj} {color}.",
                  f"{person} menemukan {obj} berwarna {color} di samping {other_obj} milik {other}.",
                  f"Di samping {other_obj} milik {other}, {person} menunjuk {obj}; warnanya {color}.")
        multi = (f"{person} memiliki {obj} {color}. {other} memiliki {other_obj} {other_color}.",
                 f"{other} punya {other_obj} {other_color}. {person} punya {obj} {color}.",
                 f"{other_obj} milik {other} berwarna {other_color}; {obj} milik {person} berwarna {color}.",
                 f"{other} membawa {other_obj} {other_color}, sedangkan {person} membawa {obj} {color}.")
        context = single[template] if level in (1, 2) else multi[template]
        question = (f"Apa warna {obj} yang dilihat {person}?" if level in (1, 2)
                    else f"Apa warna {obj} milik {person}?")
        if missing:
            question = f"Berapa usia {person}?"
        answer = "tidak diketahui" if missing else color
    return context, question, answer


def _row(split: str, index: int, facts: dict, language: str, level: int,
         template: int, pair: str | None, variant: int | None) -> dict:
    missing = level == 4
    context, question, answer = render(facts, language, level, template, missing=missing)
    return {"id": f"{split}-{index:05d}", "split": split,
            "track": "project-authored-deterministic", "language": language,
            "level": level, "pair_id": pair, "variant": variant, "template": template,
            "facts": facts, "context": context, "question": question, "answer": answer}


def build(folder: Path, *, train_rows: int = 1000, evaluation_rows: int = 100,
          train_seed: int = 606, evaluation_seed: int = 1606) -> dict:
    if folder.exists():
        raise FileExistsError(folder)
    if train_rows % 10 or evaluation_rows % 10:
        raise ValueError("Each split size must be divisible by ten")
    folder.mkdir(parents=True)
    used_groups: set[tuple] = set()
    seen_text: set[str] = set()
    manifest = {"generator": "v06-grounded-v1", "created_utc": utc_now(),
                "train_seed": train_seed, "evaluation_seed": evaluation_seed,
                "license": "Project-authored English and Indonesian grammars; deterministic fact rules",
                "splits": {}, "notes": "80% answerable, 20% missing in each split; paired swaps among answerable rows"}
    for split in SPLITS:
        total = train_rows if split == "train" else evaluation_rows
        rng = random.Random(train_seed if split == "train" else
                            evaluation_seed + SPLITS.index(split) * 1009)
        names = UNSEEN_NAMES if split == "test_names" else NAMES
        paired_rows = total * 4 // 5
        rows: list[dict] = []
        tries = 0
        while len(rows) < paired_rows:
            tries += 1
            if tries > total * 2000:
                raise RuntimeError(f"Could not generate enough distinct groups for {split}")
            pair_index = len(rows) // 2
            language = ("en", "id")[pair_index % 2]
            person, other = rng.sample(names, 2)
            object_index, other_object = rng.sample(range(6), 2)
            group = (person, other, object_index, other_object, language)
            if group in used_groups:
                continue
            used_groups.add(group)
            # Color labels are balanced over each six pairs. The reserved combo
            # appears only in its designated test split, never in training.
            color = (pair_index // 2) % 6
            if split == "test_combos":
                color = object_index
            elif color == object_index:
                color = (color + 1) % 6
            alternate = (color + 3) % 6
            if split != "test_combos" and alternate == object_index:
                alternate = (alternate + 1) % 6
            other_color = (color + 2) % 6
            template = TEST_TEMPLATE if split == "test_templates" else rng.choice(TRAIN_TEMPLATES)
            level = (1 if pair_index % 10 < 3 else 2 if pair_index % 10 < 6 else 3)
            if split == "test_distractor":
                level = 3
                other_color = (color + 1) % 6  # neither target variant equals the distractor
            pair_id = f"{split}-pair-{pair_index:05d}"
            for variant, chosen_color in enumerate((color, alternate)):
                facts = {"person": person, "other": other,
                         "object": object_index, "other_object": other_object,
                         "color": chosen_color, "other_color": other_color}
                row = _row(split, len(rows), facts, language, level, template, pair_id, variant)
                key = text_hash(row["context"] + "\n" + row["question"])
                if key in seen_text:
                    raise RuntimeError("Duplicate context/question after group assignment")
                seen_text.add(key)
                rows.append(row)
        while len(rows) < total:
            index = len(rows)
            language = ("en", "id")[(index - paired_rows) % 2]
            person, other = rng.sample(names, 2)
            object_index, other_object = rng.sample(range(6), 2)
            group = (person, other, object_index, other_object, language)
            if group in used_groups:
                continue
            used_groups.add(group)
            color = rng.choice([i for i in range(6) if i != object_index])
            facts = {"person": person, "other": other, "object": object_index,
                     "other_object": other_object, "color": color, "other_color": (color + 2) % 6}
            template = TEST_TEMPLATE if split == "test_templates" else rng.choice(TRAIN_TEMPLATES)
            row = _row(split, index, facts, language, 4, template, None, None)
            key = text_hash(row["context"] + "\n" + row["question"])
            if key in seen_text:
                continue
            seen_text.add(key)
            rows.append(row)
        file = folder / f"{split}.jsonl"
        file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        manifest["splits"][split] = {"file": file.name, "sha256": sha256(file),
                                     "count": len(rows), "answer_distribution": dict(Counter(r["answer"] for r in rows)),
                                     "level_distribution": dict(Counter(str(r["level"]) for r in rows))}
    write_json(folder / "manifest.json", manifest)
    return manifest


def verify(folder: Path) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["generator"] != "v06-grounded-v1" or set(manifest["splits"]) != set(SPLITS):
        raise ValueError("Wrong v0.6 dataset schema")
    groups: dict[tuple, str] = {}
    prompts: set[str] = set()
    result = {}
    for split in SPLITS:
        entry = manifest["splits"][split]
        file = folder / entry["file"]
        if sha256(file) != entry["sha256"]:
            raise ValueError(f"Hash changed: {split}")
        rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
        if len(rows) != entry["count"]:
            raise ValueError("Row count changed")
        pairs: dict[str, list[dict]] = {}
        for row in rows:
            facts = row["facts"]
            group = (facts["person"], facts["other"], facts["object"], facts["other_object"], row["language"])
            if group in groups and groups[group] != split:
                raise ValueError("Fact group leaked across splits")
            groups[group] = split
            key = text_hash(row["context"] + "\n" + row["question"])
            if key in prompts:
                raise ValueError("Duplicate or near-duplicate prompt")
            prompts.add(key)
            if render(facts, row["language"], row["level"], row["template"],
                      missing=row["level"] == 4) != (row["context"], row["question"], row["answer"]):
                raise ValueError("Incorrect rule answer")
            if split == "train" and (row["template"] == TEST_TEMPLATE or
                                      facts["object"] == facts["color"] or
                                      facts["person"] in UNSEEN_NAMES):
                raise ValueError("Reserved structure leaked into training")
            if row["pair_id"]:
                pairs.setdefault(row["pair_id"], []).append(row)
        if sum(r["level"] == 4 for r in rows) != len(rows) // 5:
            raise ValueError("Missing-information proportion changed")
        for pair in pairs.values():
            if len(pair) != 2 or pair[0]["question"] != pair[1]["question"] or pair[0]["answer"] == pair[1]["answer"]:
                raise ValueError("Broken counterfactual pair")
            changed = {k for k in pair[0]["facts"] if pair[0]["facts"][k] != pair[1]["facts"][k]}
            if changed != {"color"}:
                raise ValueError("Counterfactual changes more than target color")
        result[split] = {"rows": len(rows), "pairs": len(pairs),
                         "sha256": entry["sha256"], "levels": entry["level_distribution"]}
    return {"splits": result, "unique_groups": len(groups), "unique_prompts": len(prompts),
            "manifest_sha256": sha256(folder / "manifest.json")}
