"""Frozen bilingual diagnostic levels; retains raw continuations and old 104 set."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import torch

from .data import evaluate_loss, open_tokens
from .generate import generate_text, load_trained
from .v02_quality import evaluate as evaluate_104
from .utils import atomic_json

# Authored before v0.3 training. These situations are not sourced from corpus pages.
CASES = [
    ("B", "en", "The lantern is amber. What color is the lantern? Answer:", "amber"),
    ("B", "en", "Rina carries a basket. What does Rina carry? Answer:", "basket"),
    ("B", "en", "The puppy sleeps under the bench. Where does it sleep? Answer:", "under the bench"),
    ("B", "en", "Niko repaired the clock. Who repaired it? Answer:", "niko"),
    ("B", "id", "Topi milik Sari berwarna kuning. Apa warna topinya? Jawaban:", "kuning"),
    ("B", "id", "Bima membawa payung ke sekolah. Apa yang dibawa Bima? Jawaban:", "payung"),
    ("B", "id", "Seekor burung hinggap di pagar. Di mana burung itu hinggap? Jawaban:", "pagar"),
    ("B", "id", "Lina menanam pohon mangga. Siapa yang menanam pohon? Jawaban:", "lina"),
    ("C", "en", "A card says: 'Dara's bicycle is teal.' What color is Dara's bicycle? Answer:", "teal"),
    ("C", "en", "The note names its writer as Omar. Who wrote the note? Answer:", "omar"),
    ("C", "en", "Maya packed three apples and one pear. How many pears did Maya pack? Answer:", "one"),
    ("C", "en", "Ivo visited a museum on Tuesday. Which day did he visit? Answer:", "tuesday"),
    ("C", "en", "Sena owns a notebook. What color is it? Answer:", "unknown"),
    ("C", "id", "Pada label tertulis: 'Sepatu Dodi berwarna hitam.' Apa warna sepatu Dodi? Jawaban:", "hitam"),
    ("C", "id", "Surat itu ditulis oleh Wati. Siapa penulis surat? Jawaban:", "wati"),
    ("C", "id", "Tono membawa dua jeruk dan satu apel. Berapa apel yang dibawa Tono? Jawaban:", "satu"),
    ("C", "id", "Rani datang pada hari Jumat. Kapan Rani datang? Jawaban:", "jumat"),
    ("C", "id", "Ayu memiliki tas. Apa warna tas Ayu? Jawaban:", "tidak diketahui"),
    ("D", "en", "<|user|>Hello, my name is Ben.<|assistant|>", "hello"),
    ("D", "en", "<|user|>Thank you for your help.<|assistant|>", "welcome"),
    ("D", "en", "<|user|>Good morning!<|assistant|>", "good morning"),
    ("D", "id", "<|user|>Halo, nama saya Nisa.<|assistant|>", "halo"),
    ("D", "id", "<|user|>Terima kasih atas bantuanmu.<|assistant|>", "sama-sama"),
    ("D", "id", "<|user|>Selamat pagi!<|assistant|>", "selamat pagi"),
]
CONTINUATIONS = [
    ("en", "The small garden behind the house"),
    ("en", "A student opened her notebook and"),
    ("en", "The bus stopped near the market"),
    ("id", "Di halaman rumah ada seekor"),
    ("id", "Anak itu pergi ke sekolah dengan"),
    ("id", "Pada pagi hari, ibu menyiapkan"),
]


def score(raw: str, expected: str) -> bool:
    """Predeclared conservative lexical scorer; still requires manual review."""
    first = raw.split("<|endofdoc|>", 1)[0].splitlines()[0].strip().casefold() if raw else ""
    first = re.sub(r"[^\w\s-]", " ", first)
    first = re.sub(r"\s+", " ", first).strip()
    if not first:
        return False
    if expected in {"unknown", "tidak diketahui"}:
        return any(term in first for term in ("unknown", "not stated", "not given", "tidak diketahui", "tidak disebutkan"))
    if re.search(r"\b(not|bukan|tidak)\s+" + re.escape(expected) + r"\b", first):
        return False
    return bool(re.search(r"(?<!\w)" + re.escape(expected) + r"(?!\w)", first))


def evaluate(checkpoint: Path, manifest_path: Path, output: Path,
             old104_output: Path | None = None) -> dict:
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(8)
    loaded = load_trained(checkpoint, manifest_path)
    language_losses = {}
    for split in ("validation", "test"):
        for language in ("en", "id"):
            name = f"{split}_{language}"
            tokens = open_tokens(manifest_path, loaded.manifest, name)
            loss, count = evaluate_loss(loaded.model, tokens,
                                        loaded.model.config.context_length, 4)
            language_losses[name] = {"cross_entropy": loss, "perplexity": math.exp(loss),
                                     "evaluated_tokens": count}
    rows = []
    for level, language, prompt, expected in CASES:
        result = generate_text(loaded, prompt, max_new_tokens=32,
                               greedy=True, stop_on_eod=True)
        rows.append({"level": level, "language": language, "prompt": prompt,
                     "expected": expected, "raw_output": result["generated_text"],
                     "generated_ids": result["generated_ids"],
                     "correct_automatic": score(result["generated_text"], expected)})
    samples = [{"language": lang, **generate_text(loaded, prompt, max_new_tokens=32,
                                                     greedy=True, stop_on_eod=True)}
               for lang, prompt in CONTINUATIONS]
    result = {"checkpoint": str(checkpoint.resolve()), "manifest": str(manifest_path.resolve()),
              "settings": {"greedy": True, "max_new_tokens": 32, "stop_on_eod": True},
              "language_losses": language_losses,
              "diagnostic_correct": sum(row["correct_automatic"] for row in rows),
              "diagnostic_total": len(rows), "cases": rows, "continuations": samples,
              "limitations": "This is a small hand-constructed diagnostic. Lexical scoring may over/under count; manually inspect raw output."}
    if old104_output:
        old = evaluate_104(checkpoint, manifest_path, old104_output,
                           max_new_tokens=12, role_wrapped=True)
        result["frozen_104_correct"] = old["total_correct_automatic"]
        result["frozen_104_output"] = str(old104_output.resolve())
    atomic_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--old104-output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.manifest, args.output, args.old104_output)
    print(json.dumps({"language_losses": result["language_losses"],
                      "diagnostic_correct": result["diagnostic_correct"],
                      "diagnostic_total": result["diagnostic_total"],
                      "frozen_104_correct": result.get("frozen_104_correct")}, indent=2))


if __name__ == "__main__":
    main()
