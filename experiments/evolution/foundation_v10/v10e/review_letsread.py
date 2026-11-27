"""Convert rights-reviewed book previews into immutable work-level partitions.

The review file fixes split and story-page decisions before any model training.
No source is downloaded here; confirmation is sealed as a work-level holdout.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from experiments.evolution.foundation_v10.src.corpus import language_check, normalize
from experiments.tinylm.src.tokenizer import load_tokenizer
from .audit import BASE, OLD, rows, token_efficiency
from .protocol import check_overlap, digest, freeze
from .storyweaver import TextOnly

HERE = Path(__file__).resolve().parent
SLICE = HERE / "acquisitions" / "letsread-20261020"


def extract_story(book: dict, last_story_page: int) -> str:
    pages = book.get("pages")
    if not isinstance(pages, list) or not 1 <= last_story_page <= len(pages):
        raise ValueError("invalid reviewed story-page boundary")
    if [page.get("pageNum") for page in pages] != list(range(1, len(pages) + 1)):
        raise ValueError("page sequence is incomplete")
    parts = []
    for page in pages[:last_story_page]:
        parser = TextOnly()
        parser.feed(page.get("extractedLongContentValue") or "")
        clean = normalize(parser.text()).replace("\u00a0", " ")
        if clean:
            parts.append(clean)
    text = "\n\n".join(parts)
    if len(text) < 200 or "<br" in text or "\ufffd" in text or "\x00" in text:
        raise ValueError("story text too short or corrupt")
    if not language_check(text, "id"):
        raise ValueError("Indonesian language check failed")
    if any(marker in text for marker in ("Badan Pengembangan dan Pembinaan Bahasa",
                                        "Dipersembahkan oleh", "Pertanyaan:", "Lisensi:")):
        raise ValueError("story extraction includes publisher backmatter")
    return text


def reviewed_record(book: dict, raw: bytes, decision: dict) -> dict:
    if decision.get("decision") != "accept":
        raise ValueError("quarantined book cannot be admitted")
    if (book.get("license") != "CC-BY-4.0" or
            (book.get("masterBookMetaData") or {}).get("license") != "CC-BY-4.0" or
            book.get("languageId") != "6260074016145408"):
        raise ValueError("original and Indonesian preview must both state CC BY 4.0")
    family = book.get("masterBookId")
    if not isinstance(family, str) or not family:
        raise ValueError("missing work-family identity")
    roles = book.get("collaboratorsByRole") or {}
    authors = [x.get("name", "").strip() for x in roles.get("AUTHOR", []) if x.get("name")]
    publishers = [x.get("name", "").strip() for x in roles.get("PUBLISHER", []) if x.get("name")]
    contributors = [str(x).strip() for x in book.get("contributingUsers") or [] if str(x).strip()]
    if not authors or not publishers or not contributors:
        raise ValueError("incomplete creator, publisher, or Indonesian contributor credits")
    illustrators = [x.get("name", "").strip() for x in roles.get("ILLUSTRATOR", []) if x.get("name")]
    editors = [x.get("name", "").strip() for x in roles.get("EDITOR", []) if x.get("name")]
    source_url = f"https://www.letsreadasia.org/book/{family}?bookLang=6260074016145408"
    text = extract_story(book, decision["last_story_page"])
    title = book["name"].strip()
    credit = (f"{title}; original author: {', '.join(authors)}; publisher: {', '.join(publishers)}; "
              f"Indonesian contributors (roles as listed by source): {', '.join(contributors)}; "
              f"illustrator: {', '.join(illustrators) or 'not listed'}; "
              f"editor: {', '.join(editors) or 'not listed'}; "
              f"CC BY 4.0; {source_url}; story text extracted from pages 1-{decision['last_story_page']}, "
              "HTML markup and publisher backmatter removed.")
    return {"work_id": f"letsread:{book['id']}", "family_id": f"letsread:{family}",
            "group_id": f"letsread:{family}", "title": title, "author": ", ".join(authors),
            "publisher": ", ".join(publishers), "indonesian_contributors": contributors,
            "illustrators": illustrators, "editors": editors,
            "source_url": source_url, "rights_url": source_url,
            "original_url": book.get("originalUrl") or None,
            "license": "CC BY 4.0", "attribution": credit, "rights_reviewed": True,
            "language": "id", "era": "contemporary", "genre": decision.get("genre", "narrative"),
            "source_id": "letsread_indonesian_ccby_v10e", "split": decision["split"],
            "text": text, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "story_pages": decision["last_story_page"], "quality_review": decision["review"]}


def prepare(slice_dir: Path, output: Path, review_path: Path | None = None) -> dict:
    review_path = review_path or slice_dir / "work_review.json"
    review = json.loads(review_path.read_text(encoding="utf-8"))
    records, rejected = [], []
    for family, decision in sorted(review["works"].items()):
        raw_path = slice_dir / "raw" / f"{family}.json"
        raw = raw_path.read_bytes()
        book = json.loads(raw.decode("utf-8"))
        if book.get("masterBookId") != family:
            raise ValueError("raw preview and reviewed family ID differ")
        if decision["decision"] != "accept":
            rejected.append({"family_id": family, "reason": decision["reason"],
                             "raw_sha256": digest(raw_path)})
            continue
        records.append(reviewed_record(book, raw, decision))
    frozen = [row for split in ("train", "validation", "test")
              for row in rows(BASE / f"{split}.jsonl")]
    check_overlap(records, frozen)
    old_manifest = json.loads((OLD / "manifest.json").read_text(encoding="utf-8"))
    old_tokenizer = load_tokenizer(OLD / "tokenizer.json", 8192, old_manifest["tokenizer_sha256"])
    base_manifest = json.loads((BASE / "manifest.json").read_text(encoding="utf-8"))
    candidate = load_tokenizer(BASE / "tokenizer.json", 8192, base_manifest["tokenizer_sha256"])
    partition = freeze(records, frozen, output, old_tokenizer, old_manifest["tokenizer_sha256"])
    for split in ("train", "narrative_validation", "narrative_confirmation"):
        subset = [r for r in records if r["split"] == split]
        partition["splits"][split]["v10d_tokenizer_tokens"] = sum(
            len(candidate.encode(r["text"]).ids) + 1 for r in subset)
        partition["splits"][split]["v10c_tokenizer_tokens_with_eod"] = sum(
            len(old_tokenizer.encode(r["text"]).ids) + 1 for r in subset)
        partition["splits"][split]["v10c_efficiency"] = token_efficiency(old_tokenizer, [r["text"] for r in subset])
        partition["splits"][split]["v10d_efficiency"] = token_efficiency(candidate, [r["text"] for r in subset])
    partition.update({"source": "Let's Read", "source_catalog_sha256": digest(slice_dir / "raw/catalog-100.json"),
                      "additional_catalog_sha256": digest(slice_dir / "raw/catalog-201.json") if (slice_dir / "raw/catalog-201.json").exists() else None,
                      "review_sha256": digest(review_path), "rejected": rejected,
                      "acquisition_budget": json.loads((slice_dir / "budget.json").read_text(encoding="utf-8")),
                      "baseline_corpus_id": BASE.name, "baseline_manifest_sha256": digest(BASE / "manifest.json"),
                      "admitted_works": len(records), "rejected_works": len(rejected),
                      "confirmation_sealed": True, "training_started": False})
    (output / "manifest.json").write_text(json.dumps(partition, indent=2, ensure_ascii=False), encoding="utf-8")
    return partition


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=SLICE / "work_review.json")
    parser.add_argument("--output", type=Path, default=HERE / "datasets" / "letsread-work-splits-20261020")
    args = parser.parse_args()
    print(json.dumps(prepare(SLICE, args.output, args.review), ensure_ascii=False, indent=2))
