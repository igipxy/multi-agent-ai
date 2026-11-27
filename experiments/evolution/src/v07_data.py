"""Bilingual question-target curriculum; labels come only from structured facts."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from .common import sha256, text_hash, utc_now, write_json
from .dataset_generator import COLORS, NAMES, OBJECTS, UNSEEN_NAMES

SPLITS = ("train", "validation", "test_id", "test_combinations", "test_names",
          "test_templates", "test_distractors", "confirmation")
EVALUATION = SPLITS[1:]


def render(facts: dict, language: str, template: int, target: int | None) -> tuple[str, str, str]:
    if language not in {"en", "id"} or template not in range(4) or target not in (None, 0, 1):
        raise ValueError("Invalid v0.7 rendering request")
    local = 0 if language == "en" else 1
    entries = facts["entries"]
    def clause(entry: dict) -> str:
        person = entry["person"]
        obj = OBJECTS[entry["object"]][local]
        color = COLORS[entry["color"]][local]
        if language == "en":
            return (f"{person} has a {color} {obj}", f"{person} carries a {color} {obj}",
                    f"A {color} {obj} belongs to {person}", f"The {obj} of {person} is {color}")[template]
        return (f"{person} memiliki {obj} {color}", f"{person} membawa {obj} {color}",
                f"{obj} {color} itu milik {person}", f"{obj} milik {person} berwarna {color}")[template]
    order = list(range(len(entries)))
    if template in (1, 3):
        order.reverse()
    context = ". ".join(clause(entries[index]) for index in order) + "."
    if target is None:
        person = entries[0]["person"]
        question = f"How old is {person}?" if language == "en" else f"Berapa usia {person}?"
        answer = "unknown" if language == "en" else "tidak diketahui"
    else:
        item = entries[target]
        obj = OBJECTS[item["object"]][local]
        person = item["person"]
        question = (f"What color is {person}'s {obj}?" if language == "en"
                    else f"Apa warna {obj} milik {person}?")
        answer = COLORS[item["color"]][local]
    return context, question, answer


def _row(split: str, index: int, facts: dict, language: str, template: int,
         target: int | None, context_variant: int,
         question_pair: str | None, fact_pair: str | None, level: int) -> dict:
    context, question, answer = render(facts, language, template, target)
    return {"id": f"{split}-{index:05d}", "split": split, "track": "project-authored-deterministic",
            "language": language, "template": template, "facts": facts, "target": target,
            "context_variant": context_variant, "question_pair_id": question_pair,
            "fact_pair_id": fact_pair, "level": level, "context": context,
            "question": question, "answer": answer}


def _group(rng: random.Random, split: str, group_index: int) -> tuple[dict, str, int]:
    language = ("en", "id")[group_index % 2]
    names = UNSEEN_NAMES if split == "test_names" else NAMES
    count = 3 if split == "test_distractors" or group_index % 4 == 0 else 2
    people = rng.sample(names, count)
    first_object = rng.randrange(6)
    second_object = first_object if split == "test_distractors" else rng.choice([x for x in range(6) if x != first_object])
    objects = [first_object, second_object] + ([rng.randrange(6)] if count == 3 else [])
    first_color = (group_index // 2) % 6
    if split == "test_combinations":
        first_color = first_object
    elif first_color == first_object:
        first_color = (first_color + 1) % 6
    second_color = (first_color + 2) % 6
    while second_color in {first_color, second_object}:
        second_color = (second_color + 1) % 6
    colors = [first_color, second_color] + ([(first_color + 4) % 6] if count == 3 else [])
    facts = {"entries": [{"person": person, "object": obj, "color": color}
                         for person, obj, color in zip(people, objects, colors)]}
    return facts, language, count


def build(folder: Path, *, train_groups: int = 200, validation_groups: int = 100,
          test_groups: int = 30, train_seed: int = 707, evaluation_seed: int = 1707,
          group_builder=None, single_selector=None) -> dict:
    if folder.exists():
        raise FileExistsError(folder)
    if any(value < 10 or value % 2 for value in (train_groups, validation_groups, test_groups)):
        raise ValueError("Group counts must be even and at least ten")
    folder.mkdir(parents=True)
    group_builder = group_builder or _group
    single_selector = single_selector or (lambda index: index % 4 == 0)
    manifest = {"generator": "v07-question-grounding-v1", "created_utc": utc_now(),
                "train_seed": train_seed, "evaluation_seed": evaluation_seed,
                "license": "Project-authored English/Indonesian grammar; rule-derived answers",
                "splits": {}, "sealed_confirmation": True}
    used_group_keys: set[tuple] = set()
    used_prompts: set[str] = set()
    used_single_facts: set[tuple] = set()
    for split in SPLITS:
        group_count = train_groups if split == "train" else validation_groups if split in ("validation", "confirmation") else test_groups
        rng = random.Random(train_seed if split == "train" else evaluation_seed + 1009 * SPLITS.index(split))
        rows = []
        attempts = 0
        for group_index in range(group_count):
            while True:
                attempts += 1
                if attempts > group_count * 10000:
                    raise RuntimeError("Insufficient independent fact groups")
                facts, language, count = group_builder(rng, split, group_index)
                group_key = (language, tuple((entry["person"], entry["object"]) for entry in facts["entries"]))
                if group_key not in used_group_keys:
                    used_group_keys.add(group_key)
                    break
            template = 3 if split == "test_templates" else rng.choice((0, 1, 2))
            original_color = facts["entries"][0]["color"]
            swap_color = (original_color + 3) % 6
            forbidden = {original_color, facts["entries"][1]["color"], facts["entries"][0]["object"]}
            while swap_color in forbidden:
                swap_color = (swap_color + 1) % 6
            for variant in (0, 1):
                version = {"entries": [entry.copy() for entry in facts["entries"]]}
                if variant:
                    version["entries"][0]["color"] = swap_color
                context_pair_id = f"{split}-group-{group_index:05d}-context-{variant}"
                for target in (0, 1):
                    level = 4 if count == 3 else 2 if target == 0 else 3
                    row = _row(split, len(rows), version, language, template, target, variant,
                               context_pair_id, f"{split}-group-{group_index:05d}-target0" if target == 0 else None,
                               level)
                    key = text_hash(row["context"] + "\n" + row["question"])
                    if key in used_prompts:
                        raise RuntimeError("Duplicate prompt despite distinct fact group")
                    used_prompts.add(key)
                    rows.append(row)
            # Reserve single-fact triples across splits; a shared person/object
            # with another color is allowed, but exact fact triples are not.
            if single_selector(group_index):
                first = facts["entries"][0]
                single_key = (language, first["person"], first["object"], first["color"])
                single = {"entries": [first.copy()]}
                row = _row(split, len(rows), single, language, template, 0, 0, None, None, 1)
                key = text_hash(row["context"] + "\n" + row["question"])
                if single_key not in used_single_facts and key not in used_prompts:
                    used_single_facts.add(single_key)
                    used_prompts.add(key)
                    rows.append(row)
            row = _row(split, len(rows), facts, language, template, None, 0, None, None, 0)
            key = text_hash(row["context"] + "\n" + row["question"])
            if key in used_prompts:
                raise RuntimeError("Duplicate missing-information prompt")
            used_prompts.add(key)
            rows.append(row)
        file = folder / f"{split}.jsonl"
        file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        manifest["splits"][split] = {"file": file.name, "sha256": sha256(file), "count": len(rows),
                                     "question_pairs": group_count * 2, "fact_pairs": group_count,
                                     "language_counts": dict(Counter(row["language"] for row in rows)),
                                     "target_counts": dict(Counter(str(row["target"]) for row in rows)),
                                     "answer_counts": dict(Counter(row["answer"] for row in rows))}
    write_json(folder / "manifest.json", manifest)
    return manifest


def verify(folder: Path) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("generator") != "v07-question-grounding-v1" or set(manifest["splits"]) != set(SPLITS):
        raise ValueError("Wrong v0.7 dataset schema")
    groups: dict[tuple, str] = {}
    prompts: set[str] = set()
    audits = {}
    for split in SPLITS:
        entry = manifest["splits"][split]
        file = folder / entry["file"]
        if sha256(file) != entry["sha256"]:
            raise ValueError(f"Frozen {split} changed")
        rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
        if len(rows) != entry["count"]:
            raise ValueError("Frozen count changed")
        q_pairs: dict[str, list[dict]] = {}
        f_pairs: dict[str, list[dict]] = {}
        for row in rows:
            if render(row["facts"], row["language"], row["template"], row["target"]) != (
                    row["context"], row["question"], row["answer"]):
                raise ValueError("Rule label mismatch")
            key = text_hash(row["context"] + "\n" + row["question"])
            if key in prompts:
                raise ValueError("Exact prompt duplicate")
            prompts.add(key)
            names_objects = tuple((item["person"], item["object"]) for item in row["facts"]["entries"])
            if len(names_objects) > 1:
                group = (row["language"], names_objects)
                if group in groups and groups[group] != split:
                    raise ValueError("Near-duplicate fact group leaked")
                groups[group] = split
            if split == "train" and (row["template"] == 3 or
                                      any(item["object"] == item["color"] for item in row["facts"]["entries"][:2]) or
                                      any(item["person"] in UNSEEN_NAMES for item in row["facts"]["entries"])):
                raise ValueError("Held-out template/name leaked into training")
            if row["question_pair_id"]:
                q_pairs.setdefault(row["question_pair_id"], []).append(row)
            if row["fact_pair_id"]:
                f_pairs.setdefault(row["fact_pair_id"], []).append(row)
        for pair in q_pairs.values():
            if len(pair) != 2 or pair[0]["context"] != pair[1]["context"] or {x["target"] for x in pair} != {0, 1}:
                raise ValueError("Broken question-switch pair")
            if pair[0]["answer"] == pair[1]["answer"]:
                raise ValueError("Question switch has identical labels")
        for pair in f_pairs.values():
            if len(pair) != 2 or pair[0]["question"] != pair[1]["question"] or pair[0]["answer"] == pair[1]["answer"]:
                raise ValueError("Broken fact-swap pair")
            entries_a, entries_b = pair[0]["facts"]["entries"], pair[1]["facts"]["entries"]
            differences = [(i, key) for i, (left, right) in enumerate(zip(entries_a, entries_b))
                           for key in left if left[key] != right[key]]
            if differences != [(0, "color")]:
                raise ValueError("Fact swap changes more than one relevant attribute")
        if len(q_pairs) != entry["question_pairs"] or len(f_pairs) != entry["fact_pairs"]:
            raise ValueError("Pair count changed")
        audits[split] = {"rows": len(rows), "question_pairs": len(q_pairs), "fact_pairs": len(f_pairs),
                         "sha256": entry["sha256"]}
    return {"splits": audits, "manifest_sha256": sha256(folder / "manifest.json"),
            "unique_prompts": len(prompts), "unique_multifact_groups": len(groups)}
