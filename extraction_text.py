"""
Phase 3: digital text path. Plain text from Poppler (pdftotext), no Docling.

Used only when the inspection (pdf_inspection.py) routes a PDF to "text" AND EXTRACTION_ROUTER is on.
Output is the same kind of value as Docling's chunks: a list of strings, each starting with its page number.

Before chunking, header and footer lines that repeat on many pages are removed, and bare page numbers too.
Chunks never cross a page. The size (CHUNK_WORDS) is a rough guess (about 512 tokens of English), not tuned.
"""

import re
import subprocess
from collections import Counter

CHUNK_WORDS = 300
EDGE_LINES = 2                 # header/footer candidates: the first and last 2 text lines of a page
BARE_PAGE_NUMBER = re.compile(r"^\s*(page\s+)?\d+(\s+(of|/)\s+\d+)?\s*$", re.IGNORECASE)


def read_pages(path):
    """One text per page, in order (pdftotext puts a form feed after each page)."""
    text = subprocess.run(["pdftotext", "-layout", path, "-"], capture_output=True, text=True,
                          check=True, timeout=300).stdout
    pages = text.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    return pages


def _key(line):
    # Only "Page 3 of 9"-style lines are the same header on every page (the number changes).
    # Every other line must match exactly, so "body text 1" and "body text 2" are different lines.
    text = line.strip().lower()
    if re.search(r"\bpage\s+\d+", text):
        return re.sub(r"\d+", "#", text)
    return text


def drop_repeated_edges(pages):
    """Remove repeated header/footer lines (in the first or last EDGE_LINES lines of a page) and bare page numbers."""
    edge_keys = []
    for text in pages:
        lines = [line for line in text.splitlines() if line.strip()]
        edge_keys.append({_key(line) for line in lines[:EDGE_LINES] + lines[-EDGE_LINES:]})
    counts = Counter(key for keys in edge_keys for key in keys)
    repeated = {key for key, n in counts.items() if n >= 3 and n >= len(pages) / 2}

    cleaned = []
    for text in pages:
        lines = text.splitlines()
        nonempty = [i for i, line in enumerate(lines) if line.strip()]
        edge = set(nonempty[:EDGE_LINES] + nonempty[-EDGE_LINES:])
        kept = [line for i, line in enumerate(lines)
                if not BARE_PAGE_NUMBER.match(line)
                and not (i in edge and _key(line) in repeated)]
        cleaned.append("\n".join(kept))
    return cleaned


def chunk_pages(pages):
    """Paragraphs grouped into chunks of about CHUNK_WORDS words; each chunk starts with 'Page N:'."""
    chunks = []
    for number, text in enumerate(pages, 1):
        paragraphs = [" ".join(p.split()).split(" ") for p in re.split(r"\n\s*\n", text)]
        current = []

        def flush():
            if current:
                chunks.append(f"Page {number}:\n" + " ".join(current))
                current.clear()

        for words in paragraphs:
            if not words or words == [""]:
                continue
            for start in range(0, len(words), CHUNK_WORDS):          # a very long paragraph is cut in pieces
                piece = words[start:start + CHUNK_WORDS]
                if len(current) + len(piece) > CHUNK_WORDS:
                    flush()
                current.extend(piece)
        flush()
    return chunks


def extract_text_chunks(path):
    return chunk_pages(drop_repeated_edges(read_pages(path)))
