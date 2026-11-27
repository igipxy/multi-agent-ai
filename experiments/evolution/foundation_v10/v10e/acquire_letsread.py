"""Acquire a small, catalog-listed CC BY slice under the approved journal caps.

Run from the repository root. Existing raw responses are verified by their saved
SHA rather than fetched again. This does not admit any book to the corpus.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .letsread import CATALOG, CATALOG_NEXT, book_url, catalog_candidates, fetch_public
from .protocol import digest

HERE = Path(__file__).resolve().parent
SLICE = HERE / "acquisitions" / "letsread-20261020"


def acquire(slice_dir: Path, *, max_books: int = 8, interval: float = 1.0) -> dict:
    if not 1 <= max_books <= 12 or not 0 <= interval <= 10:
        raise ValueError("book count or request interval outside approved bounds")
    budget_path = slice_dir / "budget.json"
    catalog_path = slice_dir / "raw" / "catalog-100.json"
    existing = digest(catalog_path) if catalog_path.exists() else None
    fetch_public(CATALOG, catalog_path, budget_path=budget_path, expected_sha256=existing)
    candidates = catalog_candidates(catalog_path.read_bytes())
    results = []
    for candidate in candidates[:max_books]:
        family_id = candidate["family_id"]
        if not isinstance(family_id, str):
            results.append({**candidate, "status": "missing_master_id"})
            continue
        target = slice_dir / "raw" / f"{family_id}.json"
        prior = digest(target) if target.exists() else None
        if interval and prior is None:
            time.sleep(interval)
        try:
            fetched = fetch_public(book_url(family_id), target, budget_path=budget_path,
                                   expected_sha256=prior, max_attempts=2)
            results.append({**candidate, **fetched, "raw_path": str(target.relative_to(slice_dir))})
        except (PermissionError, RuntimeError):
            raise  # stop on access denial or exhausted cap
        except Exception as error:
            results.append({**candidate, "status": "rejected_fetch", "reason": str(error)})
    report = {"source": "Let's Read public catalog and book previews",
              "catalog_sha256": digest(catalog_path), "candidates": results,
              "budget": json.loads(budget_path.read_text(encoding="utf-8")),
              "rights_reviewed": False, "corpus_admitted": False}
    path = slice_dir / "acquisition.json"
    if path.exists():
        # A repeat produces a new immutable report; never erase prior evidence.
        index = 2
        while (slice_dir / f"acquisition-{index}.json").exists():
            index += 1
        path = slice_dir / f"acquisition-{index}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def verify_or_acquire_final(slice_dir: Path, review_path: Path, *, interval: float = 1.0) -> dict:
    """Reproduce the approved 12-work slice from a fixed review list.

    Network is used only for missing responses. Cached responses require their
    saved SHA from the acquisition manifest or caller's verified local files.
    Rights review and corpus admission remain separate offline steps.
    """
    review = json.loads(review_path.read_text(encoding="utf-8"))
    families = sorted(review["works"])
    if len(families) > 12 or not 0 <= interval <= 10:
        raise ValueError("final review exceeds approved work or interval cap")
    fixed = json.loads((slice_dir / "verified_downloads.json").read_text(encoding="utf-8"))["files"]
    if len(fixed) != len(families) + 2:
        raise ValueError("fixed download manifest does not match review work count")
    catalog_hashes = {}
    for url, name in ((CATALOG, "catalog-100.json"), (CATALOG_NEXT, "catalog-201.json")):
        path = slice_dir / "raw" / name
        if name not in fixed:
            raise ValueError("catalog absent from fixed download manifest")
        if not path.exists() and interval:
            time.sleep(interval)
        catalog_hashes[name] = fetch_public(url, path, budget_path=slice_dir / "budget.json",
                                            expected_sha256=fixed[name]["sha256"])["sha256"]
    results = []
    for family in families:
        path = slice_dir / "raw" / f"{family}.json"
        if path.name not in fixed:
            raise ValueError("book absent from fixed download manifest")
        if not path.exists() and interval:
            time.sleep(interval)
        result = fetch_public(book_url(family), path, budget_path=slice_dir / "budget.json",
                              expected_sha256=fixed[path.name]["sha256"])
        results.append({"family_id": family, **result})
    return {"review_sha256": digest(review_path), "catalog_sha256": catalog_hashes,
            "books": results, "budget": json.loads((slice_dir / "budget.json").read_text(encoding="utf-8")),
            "rights_review_and_corpus_admission": "separate offline steps"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slice", type=Path, default=SLICE)
    parser.add_argument("--max-books", type=int, default=8)
    parser.add_argument("--final-review", type=Path,
                        help="fixed 12-work review file; verify cache or acquire missing approved responses")
    args = parser.parse_args()
    if args.final_review:
        result = verify_or_acquire_final(args.slice, args.final_review)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        result = acquire(args.slice, max_books=args.max_books)
        print(json.dumps({"downloaded": sum(r["status"] == "downloaded" for r in result["candidates"]),
                          "verified_existing": sum(r["status"] == "verified_existing" for r in result["candidates"]),
                          "budget": result["budget"]}, indent=2))
