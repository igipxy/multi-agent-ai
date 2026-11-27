"""Extract scan-transcluded paragraphs from cached MediaWiki parse responses."""
from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path

from experiments.evolution.foundation_v10.src.corpus import normalize
from .acquire import atomic_json, sha256

ROOT = Path(__file__).resolve().parent


class NarrativeHTML(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.skip = 0
        self.in_paragraph = False
        self.current: list[str] = []
        self.paragraphs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        properties = dict(attrs)
        classes = set((properties.get("class") or "").split())
        if not self.depth and tag == "div" and "prp-pages-output" in classes:
            self.depth = 1
            return
        if not self.depth:
            return
        if tag == "div": self.depth += 1
        if self.skip:
            if tag not in {"br", "hr", "img", "link", "meta", "input"}:
                self.skip += 1
            return
        if tag in {"style", "script"} or "ws-noexport" in classes or "pagenum" in classes:
            self.skip = 1
            return
        if tag == "p" and not self.skip:
            self.in_paragraph = True
            self.current = []
        if tag == "br" and self.in_paragraph and not self.skip:
            self.current.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if not self.depth:
            return
        if self.skip:
            self.skip -= 1
            if tag == "div": self.depth -= 1
            return
        if tag == "p" and self.in_paragraph:
            paragraph = normalize("".join(self.current))
            if paragraph:
                self.paragraphs.append(paragraph)
            self.current = []
            self.in_paragraph = False
        if tag == "div":
            self.depth -= 1

    def handle_data(self, data: str) -> None:
        if self.depth and self.in_paragraph and not self.skip:
            self.current.append(data)


def extract(html: str) -> str:
    parser = NarrativeHTML()
    parser.feed(html)
    if parser.depth != 0 or len(parser.paragraphs) < 3:
        raise ValueError("Rendered narrative structure missing or incomplete")
    return "\n\n".join(parser.paragraphs)


def run() -> dict:
    source = json.loads((ROOT / "acquired-djamin-20261019.manifest.json").read_text(encoding="utf-8"))
    rendered = json.loads((ROOT / "rendered-djamin-20261019.manifest.json").read_text(encoding="utf-8"))
    expected = {item["section"]: item for item in source["sections"]}
    if rendered["cumulative_requests"] > 40 or len(rendered["pages"]) != 7:
        raise ValueError("Approved acquisition is incomplete or over budget")
    records, stats = [], []
    for section in rendered["pages"]:
        number = section["section"]
        path = ROOT / "raw" / f"djamin-bagian{number}-rendered.json"
        if sha256(path) != section["sha256"] or section["revision"] != expected[number]["revision"]:
            raise ValueError("Cached rendered section hash/revision mismatch")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if int(payload["parse"]["revid"]) != section["revision"]:
            raise ValueError("Rendered revision mismatch")
        text = extract(payload["parse"]["text"])
        records.append({"work_id": source["work_id"], "source_id": "wikisource_djamin_1918_v10d",
                        "group_id": f"work:{source['work_id']}",
                        "document_id": f"{source['work_id']}:section:{number}",
                        "language": "id", "genre": "narrative",
                        "source_url": "https://id.wikisource.org/wiki/Si_Djamin_dan_Si_Djohan",
                        "url": expected[number]["url"], "revision": section["revision"], "text": text})
        stats.append({"section": number, "characters": len(text), "paragraphs": text.count("\n\n") + 1})
    target = ROOT / "acquired-djamin-rendered-20261019.jsonl"
    if target.exists(): raise FileExistsError(target)
    pending = target.with_name(target.name + ".pending")
    with pending.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    pending.replace(target)
    result = {"source_manifest_sha256": sha256(ROOT / "acquired-djamin-20261019.manifest.json"),
              "render_manifest_sha256": sha256(ROOT / "rendered-djamin-20261019.manifest.json"),
              "output_sha256": sha256(target), "sections": stats,
              "total_characters": sum(item["characters"] for item in stats)}
    atomic_json(ROOT / "acquired-djamin-rendered-20261019.manifest.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
