#!/usr/bin/env python3
"""Build 10K unique, source-grouped text units from Dumas, Sidis, and Faraday."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunks(text: str, target: int, minimum: int = 180) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", clean(text))
    output, current = [], []
    for sentence in sentences:
        if len(sentence) > target * 2:
            words = sentence.split()
            sentence_parts, part = [], []
            for word in words:
                if part and len(" ".join(part + [word])) > target:
                    sentence_parts.append(" ".join(part)); part = []
                part.append(word)
            if part:
                sentence_parts.append(" ".join(part))
        else:
            sentence_parts = [sentence]
        for part in sentence_parts:
            if current and len(" ".join(current + [part])) > target:
                value = " ".join(current)
                if len(value) >= minimum:
                    output.append(value)
                current = []
            current.append(part)
    value = " ".join(current)
    if len(value) >= minimum:
        output.append(value)
    return output


def split_for(group: str) -> str:
    value = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if value < .8 else ("validation" if value < .9 else "test")


def dumas(path: Path, target: int):
    text = path.read_text(encoding="utf-8-sig")
    start = text.find("Chapter 1. Marseilles")
    if start >= 0:
        second = text.find("Chapter 1. Marseilles", start + 1)
        text = text[second if second >= 0 else start:]
    text = text.split("*** END OF THE PROJECT GUTENBERG EBOOK", 1)[0]
    matches = list(re.finditer(r"(?m)^\s*Chapter\s+(\d+)\.\s*(.*)$", text))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        chapter = f"Chapter {match.group(1)}. {match.group(2).strip()}"
        for part, value in enumerate(chunks(text[match.start():end], target)):
            yield "dumas-monte-cristo", "Alexandre Dumas", "The Count of Monte Cristo", chapter, part, value, "https://www.gutenberg.org/ebooks/1184"


def sidis(path: Path, target: int):
    for line in path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        metadata = item["metadata"]
        if metadata.get("work_id") != "sidis-animate-inanimate":
            continue
        chapter = metadata.get("chapter", "unknown")
        for part, value in enumerate(chunks(item["text"], target)):
            yield "sidis-animate-inanimate", "William James Sidis", "The Animate and the Inanimate", chapter, part, value, metadata["source_url"]


def faraday(path: Path, target: int):
    root = ET.parse(path).getroot()
    for page_index, page in enumerate(root.findall(".//OBJECT"), start=1):
        lines = []
        for line in page.findall(".//LINE"):
            value = clean(" ".join((word.text or "") for word in line.findall("WORD")))
            if value:
                lines.append(value)
        text = " ".join(lines)
        letters = sum(character.isalpha() for character in text)
        if len(text) < 180 or letters / max(len(text), 1) < .55:
            continue
        chapter = f"scan-page-block-{(page_index - 1) // 10:03d}"
        for part, value in enumerate(chunks(text, target)):
            yield "faraday-electricity-v3", "Michael Faraday", "Experimental Researches in Electricity, Volume III", chapter, page_index * 100 + part, value, "https://wellcomecollection.org/works/gt8ycgz7"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--size", type=int, default=10_000)
    parser.add_argument("--target-characters", type=int, default=420)
    parser.add_argument("--dumas", default="data/raw/monte_cristo.txt")
    parser.add_argument("--sidis-corpus", default="data/processed/corpus.jsonl")
    parser.add_argument("--faraday-ocr-xml", default="data/raw/faraday_experimental_researches_v3_djvu.xml")
    args = parser.parse_args()
    if args.size < 1 or args.target_characters < 200:
        parser.error("size must be positive and target characters at least 200")

    records = []
    sources = (
        dumas(Path(args.dumas), args.target_characters),
        sidis(Path(args.sidis_corpus), args.target_characters),
        faraday(Path(args.faraday_ocr_xml), args.target_characters),
    )
    for source in sources:
        for work_id, author, title, group, part, text, url in source:
            digest = hashlib.sha256(f"{work_id}\0{group}\0{part}\0{text}".encode()).hexdigest()
            records.append({
                "id": f"{work_id}-{digest[:16]}", "text": text,
                "metadata": {"work_id": work_id, "author": author, "title": title,
                             "source_group": group, "split": split_for(f"{work_id}:{group}"),
                             "source_url": url, "content_sha256": hashlib.sha256(text.encode()).hexdigest()},
            })
    unique = {item["metadata"]["content_sha256"]: item for item in records}
    records = list(unique.values())
    if len(records) < args.size:
        raise RuntimeError(f"only {len(records)} unique units available; reduce size or target characters")
    records.sort(key=lambda item: hashlib.sha256(item["id"].encode()).digest())
    records = records[:args.size]
    records.sort(key=lambda item: (item["metadata"]["work_id"], item["metadata"]["source_group"], item["id"]))

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8")
    report = {
        "schema_version": 1, "examples": len(records), "unique_texts": len({item["text"] for item in records}),
        "sources": Counter(item["metadata"]["work_id"] for item in records),
        "splits": Counter(item["metadata"]["split"] for item in records),
        "characters": {"min": min(map(lambda x: len(x["text"]), records)),
                       "mean": sum(map(lambda x: len(x["text"]), records)) / len(records),
                       "max": max(map(lambda x: len(x["text"]), records))},
        "faraday_provenance": {"scan": "Wellcome Collection b21495737", "pages": 613,
                               "ocr": "Internet Archive DjVu XML", "license": "Public Domain Mark"},
    }
    report_path = destination.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2, default=dict), encoding="utf-8")
    print(json.dumps(report, indent=2, default=dict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
