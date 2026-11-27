"""Frozen short-answer probes; exact raw continuations are retained for review.

These are diagnostic prompts, not a claim of broad language understanding.
Do not train on or paraphrase these scenarios into training data.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from .generate import generate_text, load_trained
from .utils import atomic_json


CONTINUATIONS = [
    "The baker opened the shop and", "At the end of the narrow road,",
    "She put the letter on", "One quiet evening the family",
    "The dog waited beside the", "Pada pagi yang cerah,",
    "Anak itu membawa sebuah", "Di pasar, ibu membeli",
]


def frozen_cases() -> list[dict[str, str]]:
    """Eight independently held-out probe families, 13 distinct situations each."""
    names = ["Mira", "Jonas", "Laila", "Bram", "Sofia", "Nolan", "Dina",
             "Rafi", "Tessa", "Hugo", "Nadia", "Felix", "Rosa"]
    colors = ["violet", "green", "orange", "silver", "brown", "pink", "yellow",
              "black", "purple", "white", "red", "blue", "gray"]
    objects = ["scarf", "cup", "kite", "bicycle", "lantern", "pencil", "hat",
               "plate", "box", "book", "umbrella", "flag", "chair"]
    places = ["library", "garden", "station", "bakery", "museum", "harbor",
              "school", "market", "studio", "theater", "farm", "clinic", "park"]
    indonesian = ["ungu", "hijau", "jingga", "perak", "cokelat", "merah muda",
                  "kuning", "hitam", "ungu tua", "putih", "merah", "biru", "abu-abu"]
    questions = [
        ("What do you say when someone greets you with hello?", "hello"),
        ("Reply briefly to: Good morning!", "good morning"),
        ("Reply briefly to: Hi there!", "hi"),
        ("Reply briefly to: Nice to meet you.", "nice to meet you"),
        ("Reply briefly to: How are you?", "fine"),
        ("Reply briefly to: Thank you!", "welcome"),
        ("Reply briefly to: See you later.", "see you"),
        ("Reply briefly to: Good evening.", "good evening"),
        ("Reply briefly to: Welcome home.", "thank you"),
        ("Reply briefly to: Have a good day.", "you too"),
        ("Reply briefly to: Congratulations!", "thank you"),
        ("Reply briefly to: Happy birthday!", "thank you"),
        ("Reply briefly to: Sorry for being late.", "okay"),
    ]
    cases: list[dict[str, str]] = []
    for i in range(13):
        name, color, item, place = names[i], colors[i], objects[i], places[i]
        cases.extend([
            {"category": "greeting", "prompt": f"User: {questions[i][0]}\nAssistant:", "answer": questions[i][1]},
            {"category": "extraction", "prompt": f"{name} placed a {color} {item} beside the door.\nQuestion: What color is the {item}?\nAnswer:", "answer": color},
            {"category": "relationship", "prompt": f"{name} walked to the {place} with a {item}.\nQuestion: Where did {name} go?\nAnswer:", "answer": place},
            {"category": "pronoun", "prompt": f"{name} gave a {item} to a friend. The friend put it away.\nQuestion: What did the friend put away?\nAnswer:", "answer": item},
            {"category": "recall", "prompt": f"User: My name is {name}.\nAssistant: Nice to meet you.\nUser: What is my name?\nAssistant:", "answer": name},
            {"category": "english_question", "prompt": f"Context: A {item} is inside the {place}.\nQuestion: What is inside the {place}?\nAnswer:", "answer": item},
            {"category": "indonesian_question", "prompt": f"Cerita: {name} memiliki tas berwarna {indonesian[i]}.\nPertanyaan: Apa warna tas {name}?\nJawaban:", "answer": indonesian[i]},
            {"category": "unknown", "prompt": f"Context: {name} visited the {place}.\nQuestion: What color was {name}'s {item}?\nAnswer:", "answer": "unknown"},
        ])
    return cases


def correct(output: str, answer: str) -> bool:
    text = re.sub(r"[^\w\s-]", " ", output.casefold()).strip()
    text = re.sub(r"\s+", " ", text)
    answer = answer.casefold()
    if answer == "unknown":
        return any(phrase in text[:70] for phrase in ("unknown", "not stated", "not given", "tidak diketahui"))
    return bool(re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", text[:70]))


def evaluate(checkpoint: Path, manifest: Path, output: Path, max_new_tokens: int = 12,
             role_wrapped: bool = False) -> dict:
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(8)
    loaded = load_trained(checkpoint, manifest)
    rows = []
    for case in frozen_cases():
        prompt = ("<|user|>" + case["prompt"] + "<|assistant|>") if role_wrapped else case["prompt"]
        result = generate_text(loaded, prompt, max_new_tokens=max_new_tokens,
                               greedy=True, stop_on_eod=False)
        rows.append({**case, "inference_prompt": prompt, "raw_output": result["generated_text"],
                     "generated_ids": result["generated_ids"],
                     "correct_automatic": correct(result["generated_text"], case["answer"]),
                     "tokens_per_second": result["tokens_per_second"]})
    continuations = [generate_text(loaded, prompt, max_new_tokens=24,
                                   greedy=True, stop_on_eod=False) for prompt in CONTINUATIONS]
    counts = {category: {"correct": sum(row["correct_automatic"] for row in rows if row["category"] == category),
                         "total": sum(row["category"] == category for row in rows)}
              for category in sorted({row["category"] for row in rows})}
    baseline = sum(correct("blue", row["answer"]) for row in rows)
    result = {"checkpoint": str(checkpoint.resolve()), "manifest": str(manifest.resolve()),
              "settings": {"greedy": True, "max_new_tokens": max_new_tokens,
                           "stop_on_eod": False, "role_wrapped": role_wrapped},
              "total_correct_automatic": sum(row["correct_automatic"] for row in rows),
              "total_cases": len(rows), "constant_blue_baseline_correct": baseline,
              "by_category": counts, "cases": rows, "continuations": continuations,
              "caveat": "Lexical auto-scoring can misread nonsense or negation; manually inspect ambiguous outputs."}
    atomic_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--role-wrapped", action="store_true",
                        help="Wrap each frozen question in the tokenizer's user/assistant special tokens")
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.manifest, args.output,
                      role_wrapped=args.role_wrapped)
    print(json.dumps({key: result[key] for key in ("total_correct_automatic", "total_cases", "constant_blue_baseline_correct", "by_category")}, indent=2))


if __name__ == "__main__":
    main()
