"""Rights-gated local narrative import; no network access."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from experiments.evolution.foundation_v10.src.corpus import (encoding_problem, language_check,
    near_duplicate, normalize, sha_text, shingle_signature)
from .acquire import atomic_json, sha256

REQUIRED_RIGHTS = {"work_id", "title", "author", "publication_year", "edition",
                   "rights_basis", "rights_url", "source_url", "attribution", "license",
                   "reviewer", "approved"}
WIKI_MARKUP = re.compile(r"\{\{[^{}]*\}\}|\[\[(?:[^\]|]*\|)?([^\]]+)\]\]|<[^>]+>")


def validate_rights(rights: dict) -> None:
    if REQUIRED_RIGHTS - rights.keys() or any(not rights.get(key) for key in REQUIRED_RIGHTS):
        raise ValueError("Missing work-level rights evidence or approval")
    if rights["approved"] is not True:
        raise ValueError("Work rights not approved")
    if not str(rights["rights_url"]).startswith("https://"):
        raise ValueError("Rights evidence must be an HTTPS URL")


def extract_wikisource(raw: bytes) -> tuple[str, str, int]:
    payload = json.loads(raw.decode("utf-8"))
    pages = payload.get("query", {}).get("pages", [])
    if len(pages) != 1 or pages[0].get("missing"):
        raise ValueError("Expected exactly one existing page")
    page = pages[0]
    versions = page.get("revisions", [])
    if len(versions) != 1:
        raise ValueError("Missing or ambiguous page revision")
    revision = versions[0]
    content = revision.get("slots", {}).get("main", {}).get("content")
    if not isinstance(content, str):
        raise ValueError("Missing wikitext")
    return page["title"], content, int(revision["revid"])


def clean_text(value: str) -> str:
    stripped = value.lstrip()
    if stripped.lower().startswith("{{header"):
        depth = 0
        end = None
        for index in range(len(stripped) - 1):
            pair = stripped[index:index + 2]
            if pair == "{{": depth += 1
            elif pair == "}}":
                depth -= 1
                if depth == 0:
                    end = index + 2
                    break
        if end is None:
            raise ValueError("Unclosed Wikisource header template")
        value = stripped[end:]
    value = re.sub(r"(?im)^==\s*Catatan kaki\s*==.*$", "", value, flags=re.S)
    value = re.sub(r"<!--.*?-->", "", value, flags=re.S)
    value = WIKI_MARKUP.sub(lambda match: match.group(1) or "", value)
    value = re.sub(r"(?m)^\s*(?:={2,6}(.+?)={2,6}|\[\[Category:[^]]+\]\])\s*$",
                   lambda match: (match.group(1) or "") + "\n", value)
    return normalize(value.replace("'''", ""))


def quality_reason(text: str) -> str | None:
    if encoding_problem(text): return "invalid_unicode"
    if len(text) < 200 or len(text) > 100_000: return "length"
    if not language_check(text, "id"): return "language"
    if text.count("{{") or text.count("[[") or re.search(r"<\w+[^>]*>", text): return "markup"
    if re.search(r"(?m)^\s*\|\s*(author|translator|section|year)\s*=", text) or "}}" in text:
        return "template_residue"
    if len(set(re.findall(r"\w+", text.casefold()))) < 25: return "repetition"
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paragraphs) > 2 and len(set(paragraphs)) / len(paragraphs) < .8: return "repeated_paragraph"
    return None


def passage_index(text: str):
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = normalize(paragraph)
        if len(paragraph) >= 200:
            yield paragraph


def existing_index(*split_files: Path) -> tuple[set[str], dict[str, set[int]], set[str], set[str], dict[int, list[set[int]]]]:
    hashes, shingles, groups, paragraph_hashes = set(), {}, set(), set()
    passage_buckets: dict[int, list[set[int]]] = {}
    for path in split_files:
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                groups.add(row["group_id"])
                if row.get("language") != "id": continue
                text = normalize(row["text"])
                hashes.add(sha_text(re.sub(r"\s+", " ", text).casefold()))
                shingles[row["document_id"]] = shingle_signature(text)[1]
                for paragraph in passage_index(text):
                    paragraph_hashes.add(sha_text(re.sub(r"\s+", " ", paragraph).casefold()))
                    signature, grams = shingle_signature(paragraph)
                    for band in range(8):
                        key = (band << 8) | ((signature >> (band * 8)) & 255)
                        passage_buckets.setdefault(key, []).append(grams)
    return hashes, shingles, groups, paragraph_hashes, passage_buckets


def verify_candidates(input_jsonl: Path, rights_json: Path, baseline: Path,
                      output_jsonl: Path, report_path: Path) -> dict:
    if output_jsonl.exists() or report_path.exists():
        raise FileExistsError("Versioned output already exists")
    rights = json.loads(rights_json.read_text(encoding="utf-8"))
    rights_by_work = {item["work_id"]: item for item in rights}
    old_hashes, old_shingles, old_groups, old_passages, old_buckets = existing_index(*(baseline / f"{split}.jsonl"
                                                            for split in ("train", "validation", "test")))
    seen_hashes = set(old_hashes)
    seen_shingles = dict(old_shingles)
    accepted, rejected, records = 0, Counter(), []
    with input_jsonl.open(encoding="utf-8") as source:
        for line in source:
            try:
                row = json.loads(line)
                work = rights_by_work[row["work_id"]]
                validate_rights(work)
                if row["group_id"] != f"work:{work['work_id']}": raise ValueError("group_mismatch")
                if row["group_id"] in old_groups: raise ValueError("reserved_work_group")
                if row["language"] != "id" or row["genre"] != "narrative": raise ValueError("metadata")
                if row["source_url"] != work["source_url"]: raise ValueError("source_url")
                text = clean_text(row["text"])
                reason = quality_reason(text)
                if reason: raise ValueError(reason)
                digest = sha_text(re.sub(r"\s+", " ", text).casefold())
                if digest in seen_hashes: raise ValueError("exact_duplicate")
                grams = shingle_signature(text)[1]
                if any(near_duplicate(grams, candidate) for candidate in seen_shingles.values()):
                    raise ValueError("near_duplicate")
                for paragraph in passage_index(text):
                    p_hash = sha_text(re.sub(r"\s+", " ", paragraph).casefold())
                    if p_hash in old_passages: raise ValueError("exact_passage_overlap")
                    signature, p_grams = shingle_signature(paragraph)
                    candidates = []
                    for band in range(8):
                        key = (band << 8) | ((signature >> (band * 8)) & 255)
                        candidates.extend(old_buckets.get(key, ()))
                    if any(near_duplicate(p_grams, candidate) for candidate in candidates):
                        raise ValueError("near_passage_overlap")
                seen_hashes.add(digest)
                seen_shingles[row["document_id"]] = grams
                for paragraph in passage_index(text):
                    old_passages.add(sha_text(re.sub(r"\s+", " ", paragraph).casefold()))
                    signature, p_grams = shingle_signature(paragraph)
                    for band in range(8):
                        key = (band << 8) | ((signature >> (band * 8)) & 255)
                        old_buckets.setdefault(key, []).append(p_grams)
                row["text"] = text
                row["text_sha256"] = sha_text(text)
                row["license"] = work["license"]
                row["attribution"] = work["attribution"]
                records.append(row)
                accepted += 1
            except (KeyError, ValueError, json.JSONDecodeError) as error:
                rejected[str(error)] += 1
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    pending = output_jsonl.with_name(output_jsonl.name + ".pending")
    with pending.open("w", encoding="utf-8") as target:
        for row in records:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    pending.replace(output_jsonl)
    report = {"status": "verified_slice_only", "baseline_manifest_sha256": sha256(baseline / "manifest.json"),
              "input_sha256": sha256(input_jsonl), "rights_sha256": sha256(rights_json),
              "output_sha256": sha256(output_jsonl), "accepted": accepted,
              "rejected": dict(rejected), "accepted_work_ids": sorted({r["work_id"] for r in records})}
    atomic_json(report_path, report)
    return report
