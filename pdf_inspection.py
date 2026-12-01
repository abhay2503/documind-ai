"""
Phase 2: look at a PDF page by page (Poppler: pdfinfo, pdftotext, pdfimages) and decide the route.

    route "text"    every page is plain text (or a sparse page with no images): the fast path may be used
    route "docling" anything else: Docling runs as today (also the fallback when we are not sure)

Page kinds:
    complex    table-like layout (several wide gaps in a line)        -> docling (Docling keeps tables)
    scanned    little real text AND images on the page                 -> docling (OCR needed)
    uncertain  real text AND images on the page (charts, logos...)     -> docling (not sure it is safe)
    sparse     little real text and no images (blank, cover, page no.) -> text route is fine
    text       enough real text and no images                          -> text route is fine

Thresholds (tuned on the digital PDFs we have, see tests/test_pdf_inspection.py):
    MIN_WORDS = 30          real words (letters, 2+ chars) per page; pages below this are sparse or scanned
    TABLE_LINE_GAPS = 2     a line with 2+ runs of 3+ spaces between words looks like a table row
    TABLE_PAGE_LINES = 3    a page with 3+ table-like lines is complex

Errors never raise: a missing tool or an unreadable file gives route "docling" with the reason.

    uv run python pdf_inspection.py samples/small.pdf
"""

import re
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass, field

MIN_WORDS = 30
TABLE_LINE_GAPS = 2
TABLE_PAGE_LINES = 3

DOCLING_KINDS = {"complex", "scanned", "uncertain"}
WORD = re.compile(r"[A-Za-z]{2,}")
WIDE_GAP = re.compile(r"\S {3,}(?=\S)")
POPPLER_TOOLS = ("pdfinfo", "pdftotext", "pdfimages")


@dataclass
class Page:
    number: int
    words: int
    images: int
    table_lines: int
    kind: str


@dataclass
class Inspection:
    route: str                      # "text" or "docling"
    reason: str
    pages: list[Page] = field(default_factory=list)


def classify_page(number: int, text: str, images: int) -> Page:
    """Pure rule: one page's text and image count -> its kind. Testable without Poppler."""
    words = len(WORD.findall(text))
    table_lines = sum(1 for line in text.splitlines() if len(WIDE_GAP.findall(line)) >= TABLE_LINE_GAPS)
    if table_lines >= TABLE_PAGE_LINES:
        kind = "complex"
    elif words < MIN_WORDS:
        kind = "scanned" if images else "sparse"
    elif images:
        kind = "uncertain"
    else:
        kind = "text"
    return Page(number, words, images, table_lines, kind)


def _run(args: list[str]) -> str:
    return subprocess.run(args, capture_output=True, text=True, check=True, timeout=120).stdout


def inspect_pdf(path: str) -> Inspection:
    missing = [tool for tool in POPPLER_TOOLS if shutil.which(tool) is None]
    if missing:
        return Inspection("docling", f"poppler tool missing: {', '.join(missing)}")

    try:
        info = _run(["pdfinfo", path])
        match = re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)
        if match is None:
            return Inspection("docling", "pdfinfo did not report a page count")
        count = int(match.group(1))
        # pdftotext puts a form feed after every page, so splitting gives one text per page (+ an empty last item)
        texts = _run(["pdftotext", "-layout", path, "-"]).split("\f")
        image_rows = _run(["pdfimages", "-list", path]).splitlines()[2:]   # 2 header lines
        images = Counter(int(row.split()[0]) for row in image_rows if row.strip())
    except (subprocess.SubprocessError, OSError, ValueError) as error:
        return Inspection("docling", f"could not inspect the PDF ({type(error).__name__})")

    if count == 0:
        return Inspection("docling", "the PDF has no pages")
    if len(texts) < count:
        return Inspection("docling", "text does not match the page count")

    pages = [classify_page(n, texts[n - 1], images.get(n, 0)) for n in range(1, count + 1)]
    return route_for(pages)


def route_for(pages: list[Page]) -> Inspection:
    """Pure rule: all pages -> one route for the whole document."""
    flagged = [p for p in pages if p.kind in DOCLING_KINDS]
    if not flagged:
        return Inspection("text", "every page is text or sparse", pages)
    shown = ", ".join(f"page {p.number} {p.kind}" for p in flagged[:5])
    more = "" if len(flagged) <= 5 else f" (+{len(flagged) - 5} more)"
    return Inspection("docling", f"needs Docling: {shown}{more}", pages)


def main(paths: list[str]) -> None:
    for path in paths:
        result = inspect_pdf(path)
        print(f"{path}: route={result.route} ({result.reason})")
        for page in result.pages:
            print(f"  page {page.number}: kind={page.kind} words={page.words} images={page.images} "
                  f"table_lines={page.table_lines}")


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
