"""Deterministic bilingual facts and human-authored sentence grammars."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .common import text_hash, write_json, utc_now

TASKS = ("attribute", "ownership", "action", "recall", "missing")
NAMES = ("Ari", "Bima", "Citra", "Dewi", "Eka", "Fajar", "Gita", "Hana",
         "Iwan", "Joko", "Kiki", "Lina")
UNSEEN_NAMES = ("Maya", "Nino", "Omar", "Putri", "Rudi", "Sinta")
COLORS = (("red", "merah"), ("blue", "biru"), ("green", "hijau"),
          ("yellow", "kuning"), ("black", "hitam"), ("white", "putih"))
OBJECTS = (("bag", "tas"), ("book", "buku"), ("cup", "cangkir"),
           ("hat", "topi"), ("box", "kotak"), ("shoe", "sepatu"))
ANIMALS = (("dog", "anjing"), ("cat", "kucing"))
PET_NAMES = ("Miko", "Tobi", "Lulu", "Koko", "Nala", "Boni")


def reserved_pair(object_index: int, color_index: int) -> bool:
    return object_index == color_index


def reserved_entity(first: str, second: str) -> bool:
    return first in NAMES and second == NAMES[(NAMES.index(first) + 1) % len(NAMES)]


def render(facts: dict, task: str, language: str, template: int) -> tuple[str, str, str]:
    """Return context, question, label from structured facts, never from a model."""
    if task not in TASKS or language not in {"en", "id"} or template not in (0, 1, 2, 3):
        raise ValueError("Unknown task, language, or reviewed template")
    locale = 0 if language == "en" else 1
    person, other = facts["person"], facts["other"]
    obj, other_obj = OBJECTS[facts["object"]][locale], OBJECTS[facts["other_object"]][locale]
    color, other_color = COLORS[facts["color"]][locale], COLORS[facts["other_color"]][locale]
    animal, other_animal = ANIMALS[0][locale], ANIMALS[1][locale]
    pet, other_pet = facts["pet_name"], facts["other_pet_name"]
    if language == "en":
        contexts = {
            "attribute": [f"{person} owns a {color} {obj}. {other} owns a {other_color} {other_obj}.",
                          f"{other} has a {other_color} {other_obj}. {person} has a {color} {obj}.",
                          f"The {other_obj} of {other} is {other_color}; the {obj} of {person} is {color}.",
                          f"{person} carries a {color} {obj}, while {other} carries a {other_color} {other_obj}."],
            "ownership": [f"{person} owns a {color} {obj}. {other} owns a {other_color} {other_obj}.",
                          f"{other} has a {other_color} {other_obj}. {person} has a {color} {obj}.",
                          f"The {other_obj} belongs to {other}; the {obj} belongs to {person}.",
                          f"{person} carries a {obj}, while {other} carries a {other_obj}."],
            "action": [f"{person} gave {other} a {obj}.", f"A {obj} was given to {other} by {person}.",
                       f"At the park, {person} handed a {obj} to {other}.",
                       f"{other} received a {obj} from {person}."],
            "recall": [f"{person}'s {animal} is named {pet}. {other}'s {other_animal} is named {other_pet}.",
                       f"{other_pet} is {other}'s {other_animal}; {pet} is {person}'s {animal}.",
                       f"{person} called the {animal} {pet}; {other} called the {other_animal} {other_pet}.",
                       f"The {animal} of {person} is {pet}, while the {other_animal} of {other} is {other_pet}."],
            "missing": [f"{person} owns a {color} {obj}. {other} owns a {other_color} {other_obj}.",
                        f"{other} has a {other_color} {other_obj}. {person} has a {color} {obj}.",
                        f"The {obj} of {person} is {color}; {other} has a {other_obj}.",
                        f"{person} carries a {color} {obj}, while {other} carries a {other_obj}."],
        }
        questions = {"attribute": f"What color is {person}'s {obj}?",
                     "ownership": f"Who owns the {obj}?",
                     "action": f"Who received the {obj}?",
                     "recall": f"What is {person}'s {animal}'s name?",
                     "missing": f"How old is {person}?"}
        answer = {"attribute": color, "ownership": person, "action": other,
                  "recall": pet, "missing": "unknown"}[task]
    else:
        contexts = {
            "attribute": [f"{person} memiliki {obj} berwarna {color}. {other} memiliki {other_obj} berwarna {other_color}.",
                          f"{other} membawa {other_obj} {other_color}. {person} membawa {obj} {color}.",
                          f"{other_obj} milik {other} berwarna {other_color}; {obj} milik {person} berwarna {color}.",
                          f"{person} menyimpan {obj} {color}, sedangkan {other} menyimpan {other_obj} {other_color}."],
            "ownership": [f"{person} memiliki {obj} berwarna {color}. {other} memiliki {other_obj} berwarna {other_color}.",
                          f"{other} membawa {other_obj} {other_color}. {person} membawa {obj} {color}.",
                          f"{other_obj} milik {other}; {obj} milik {person}.",
                          f"{person} menyimpan {obj}, sedangkan {other} menyimpan {other_obj}."],
            "action": [f"{person} memberikan {obj} kepada {other}.",
                       f"{other} menerima {obj} dari {person}.",
                       f"Di taman, {person} menyerahkan {obj} kepada {other}.",
                       f"Sebuah {obj} diberikan oleh {person} kepada {other}."],
            "recall": [f"{animal} milik {person} bernama {pet}. {other_animal} milik {other} bernama {other_pet}.",
                       f"{other_pet} adalah nama {other_animal} milik {other}; {pet} nama {animal} milik {person}.",
                       f"{person} memanggil {animal} itu {pet}; {other} memanggil {other_animal} itu {other_pet}.",
                       f"Nama {animal} milik {person} adalah {pet}, sedangkan nama {other_animal} milik {other} adalah {other_pet}."],
            "missing": [f"{person} memiliki {obj} berwarna {color}. {other} memiliki {other_obj} berwarna {other_color}.",
                        f"{other} membawa {other_obj} {other_color}. {person} membawa {obj} {color}.",
                        f"{obj} milik {person} berwarna {color}; {other} memiliki {other_obj}.",
                        f"{person} menyimpan {obj} {color}, sedangkan {other} menyimpan {other_obj}."],
        }
        questions = {"attribute": f"Apa warna {obj} milik {person}?",
                     "ownership": f"Siapa pemilik {obj}?",
                     "action": f"Siapa yang menerima {obj}?",
                     "recall": f"Siapa nama {animal} milik {person}?",
                     "missing": f"Berapa usia {person}?"}
        answer = {"attribute": color, "ownership": person, "action": other,
                  "recall": pet, "missing": "tidak diketahui"}[task]
    return contexts[task][template], questions[task], answer


def _facts(rng: random.Random, split: str, task: str) -> dict:
    names = UNSEEN_NAMES if split == "test_names" else NAMES
    while True:
        person, other = rng.sample(names, 2)
        object_index, other_object = rng.sample(range(6), 2)
        if split == "test_combinations" and task in {"attribute", "ownership"}:
            color_index = object_index
        else:
            color_index = rng.choice([i for i in range(6) if i != object_index])
        other_color = rng.choice([i for i in range(6) if i != other_object])
        if split == "test_combinations" and task not in {"attribute", "ownership"}:
            other = NAMES[(NAMES.index(person) + 1) % len(NAMES)]
        elif reserved_entity(person, other):
            continue
        return {"person": person, "other": other, "object": object_index,
                "other_object": other_object, "color": color_index,
                "other_color": other_color, "pet_name": rng.choice(PET_NAMES),
                "other_pet_name": rng.choice(PET_NAMES)}


def build(folder: Path, *, train_count: int, validation_count: int,
          test_count: int, train_seed: int, evaluation_seed: int) -> dict:
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True)
    sizes = {"train": train_count, "validation": validation_count,
             "test_id": test_count, "test_combinations": test_count,
             "test_templates": test_count, "test_names": test_count}
    if any(n % (2 * len(TASKS)) for n in sizes.values()):
        raise ValueError("Split sizes must be divisible by 10 to balance task and language")
    seen_scenarios: set[str] = set()
    seen_prompts: set[str] = set()
    manifest = {"generator": "evolution-rules-v1", "train_seed": train_seed,
                "evaluation_seed": evaluation_seed, "created_utc": utc_now(),
                "license": "Project-authored templates and deterministic Python facts",
                "tracks": {"deterministic": 1.0, "teacher": 0.0, "human_foundation": 0.0},
                "splits": {}}
    for split, count in sizes.items():
        rng = random.Random(train_seed if split == "train" else
                            evaluation_seed + list(sizes).index(split) * 1009)
        rows = []
        attempts = 0
        while len(rows) < count:
            attempts += 1
            if attempts > count * 1000:
                raise RuntimeError(f"Could not generate enough unique {split} scenarios")
            task = TASKS[(len(rows) // 2) % len(TASKS)]
            lang = ("en", "id")[len(rows) % 2]
            facts = _facts(rng, split, task)
            scenario = text_hash(json.dumps(facts, sort_keys=True))
            template = 2 if split == "test_templates" else rng.choice((0, 1))
            context, question, answer = render(facts, task, lang, template)
            key = text_hash(context + "\n" + question)
            if scenario in seen_scenarios or key in seen_prompts:
                continue
            seen_scenarios.add(scenario)
            seen_prompts.add(key)
            rows.append({"id": f"{split}-{len(rows):04d}", "track": "deterministic",
                         "split": split, "task": task, "language": lang, "facts": facts,
                         "scenario_sha256": scenario, "template": template,
                         "context": context, "question": question, "answer": answer})
        file = folder / f"{split}.jsonl"
        file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        from .common import sha256
        manifest["splits"][split] = {"file": file.name, "sha256": sha256(file), "count": len(rows)}
    write_json(folder / "manifest.json", manifest)
    return manifest
