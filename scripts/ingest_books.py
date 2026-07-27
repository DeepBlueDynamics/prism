from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

try:
    import pypdf
except ImportError:
    pypdf = None


ROOT = Path(__file__).resolve().parents[1]


def chunk_text(text: str, target_size: int = 9_000, overlap: int = 750) -> list[str]:
    num_double = text.count("\n\n")
    is_paragraph = num_double > len(text) / 2000

    if is_paragraph:
        parts = [p.strip() for p in text.split("\n\n") if p.strip()]
        join_str = "\n\n"
    else:
        # Sentence-based chunking for PDFs
        clean_text = " ".join(text.splitlines())
        clean_text = " ".join(clean_text.split())
        parts = re.split(r"(?<=[.!?])\s+", clean_text)
        parts = [p.strip() for p in parts if p.strip()]
        join_str = " "

    chunks = []
    current_chunk = []
    current_len = 0

    for p in parts:
        current_chunk.append(p)
        current_len += len(p) + len(join_str)
        if current_len >= target_size:
            chunks.append(join_str.join(current_chunk))

            # Create overlap
            overlap_chunk = []
            overlap_len = 0
            for op in reversed(current_chunk):
                if overlap_len + len(op) <= overlap:
                    overlap_chunk.insert(0, op)
                    overlap_len += len(op) + len(join_str)
                else:
                    break
            current_chunk = overlap_chunk
            current_len = overlap_len

    if current_chunk:
        chunks.append(join_str.join(current_chunk))
    return chunks


def download_and_ingest():
    raw_dir = ROOT / "data" / "raw"
    processed_dir = ROOT / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # 1. Download and Ingest "The Animate and the Inanimate"
    # -------------------------------------------------------------
    sidis_url = "https://www.sidis.net/animate.pdf"
    sidis_raw_path = raw_dir / "animate.pdf"

    print(f"Downloading William James Sidis: {sidis_url}...")
    if not sidis_raw_path.exists():
        with urllib.request.urlopen(sidis_url) as resp:
            sidis_raw_path.write_bytes(resp.read())
        print(f"Saved raw PDF to {sidis_raw_path}")
    else:
        print(f"Using cached raw PDF at {sidis_raw_path}")

    if pypdf is None:
        raise ImportError("pypdf is required to process the PDF.")

    reader = pypdf.PdfReader(sidis_raw_path)
    sidis_chapters = []
    current_chapter = {"title": "Title Page", "text": "", "num": 0}
    chapter_counter = 0

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        lines = [l.strip() for l in text.splitlines() if l.strip()]

        found_heading = None
        if lines:
            first_line = " ".join(lines[0].upper().split())
            if first_line.startswith("CHAPTER ") or first_line == "PREFACE":
                found_heading = lines[0].strip()

        if found_heading:
            if current_chapter["text"]:
                sidis_chapters.append(current_chapter)
            chapter_counter += 1
            current_chapter = {"title": found_heading, "text": text, "num": chapter_counter}
        else:
            current_chapter["text"] += "\n" + text
    if current_chapter["text"]:
        sidis_chapters.append(current_chapter)

    print(f"Successfully split Sidis into {len(sidis_chapters)} chapters.")

    # -------------------------------------------------------------
    # 2. Download and Ingest "The Count of Monte Cristo"
    # -------------------------------------------------------------
    dumas_url = "https://www.gutenberg.org/files/1184/1184-0.txt"
    dumas_raw_path = raw_dir / "monte_cristo.txt"

    print(f"Downloading Alexandre Dumas: {dumas_url}...")
    if not dumas_raw_path.exists():
        with urllib.request.urlopen(dumas_url) as resp:
            dumas_raw_path.write_bytes(resp.read())
        print(f"Saved raw text to {dumas_raw_path}")
    else:
        print(f"Using cached raw text at {dumas_raw_path}")

    dumas_text = dumas_raw_path.read_text(encoding="utf-8-sig")

    start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK THE COUNT OF MONTE CRISTO ***"
    start_idx = dumas_text.find(start_marker)
    if start_idx != -1:
        dumas_text = dumas_text[start_idx + len(start_marker):]

    pattern = "Chapter 1. Marseilles"
    first_idx = dumas_text.find(pattern)
    second_idx = dumas_text.find(pattern, first_idx + len(pattern))
    if second_idx != -1:
        body_text = dumas_text[second_idx:]
    else:
        body_text = dumas_text

    end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"
    end_idx = body_text.find(end_marker)
    if end_idx != -1:
        body_text = body_text[:end_idx]

    dumas_lines = body_text.splitlines()
    dumas_chapters = []
    current_dumas_ch = {"title": "Chapter 1. Marseilles—The Arrival", "text": [], "num": 1}

    for line in dumas_lines:
        stripped = line.strip()
        m = re.match(r"^Chapter\s+(\d+)\.\s*(.*)$", stripped)
        if m:
            if current_dumas_ch["text"]:
                current_dumas_ch["text"] = "\n".join(current_dumas_ch["text"])
                dumas_chapters.append(current_dumas_ch)
            ch_num = int(m.group(1))
            current_dumas_ch = {"title": stripped, "text": [line], "num": ch_num}
        else:
            current_dumas_ch["text"].append(line)

    if current_dumas_ch["text"]:
        current_dumas_ch["text"] = "\n".join(current_dumas_ch["text"])
        dumas_chapters.append(current_dumas_ch)

    print(f"Successfully split Dumas into {len(dumas_chapters)} chapters.")

    # -------------------------------------------------------------
    # 3. Chunk and Merge into one corpus.jsonl
    # -------------------------------------------------------------
    corpus_path = processed_dir / "corpus.jsonl"
    document_count = 0
    sidis_chunk_count = 0
    dumas_chunk_count = 0

    with corpus_path.open("w", encoding="utf-8") as out:
        # Ingest Sidis
        for ch in sidis_chapters:
            ch_text = ch["text"]
            chunks = chunk_text(ch_text)
            for idx, chunk in enumerate(chunks):
                doc_id = f"sidis-ch{ch['num']}-chunk{idx}"
                if ch["num"] in [2, 3, 4, 5, 13]:
                    ch_num_mapping = {2: 1, 3: 2, 4: 3, 5: 4, 13: 12}
                    ch_id = ch_num_mapping[ch["num"]]
                    source_url = f"https://www.sidis.net/ANIM{ch_id}.htm"
                else:
                    source_url = sidis_url

                doc = {
                    "id": doc_id,
                    "text": chunk,
                    "metadata": {
                        "source_url": source_url,
                        "author": "William James Sidis",
                        "title": "The Animate and the Inanimate",
                        "chapter": ch["title"],
                        "chunk_index": idx,
                        "work_id": "sidis-animate-inanimate",
                        "topic": "sidis"
                    }
                }
                out.write(json.dumps(doc) + "\n")
                sidis_chunk_count += 1
                document_count += 1

        # Ingest Dumas
        for ch in dumas_chapters:
            ch_text = ch["text"]
            chunks = chunk_text(ch_text)
            for idx, chunk in enumerate(chunks):
                doc_id = f"dumas-ch{ch['num']}-chunk{idx}"
                doc = {
                    "id": doc_id,
                    "text": chunk,
                    "metadata": {
                        "source_url": dumas_url,
                        "author": "Alexandre Dumas",
                        "title": "The Count of Monte Cristo",
                        "chapter": ch["title"],
                        "chunk_index": idx,
                        "work_id": "dumas-monte-cristo",
                        "topic": "dumas"
                    }
                }
                out.write(json.dumps(doc) + "\n")
                dumas_chunk_count += 1
                document_count += 1

    print(f"Created corpus.jsonl at {corpus_path} with {document_count} total chunks.")
    print(f"Sidis chunks: {sidis_chunk_count}, Dumas chunks: {dumas_chunk_count}")
    return document_count


if __name__ == "__main__":
    download_and_ingest()
