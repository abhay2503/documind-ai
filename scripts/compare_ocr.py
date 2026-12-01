"""
Phase 2 measurement (not used by the worker): does Docling with OCR OFF give the same chunks as OCR ON?

For each PDF it converts the file twice (OCR on = what the worker does today, OCR off), applies the same
postprocessing and HybridChunker as s3_main.py, and reports:
    - chunk count for each run
    - how many chunks are identical (exact text, same order)
    - word-level similarity of the whole text (1.0 = identical)
    - time of each conversion

    uv run python scripts/compare_ocr.py samples/small.pdf
    uv run python scripts/compare_ocr.py eval/pdfs/*.pdf --out scripts/ocr_results.json

Local timings are not Lambda timings. Run on the same machine for both settings.
"""

import argparse
import difflib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docling.chunking import HybridChunker  # noqa: E402
from docling.datamodel.base_models import InputFormat  # noqa: E402
from docling.datamodel.pipeline_options import PdfPipelineOptions  # noqa: E402
from docling.document_converter import DocumentConverter, PdfFormatOption  # noqa: E402
from hierarchical.postprocessor import ResultPostprocessor  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

TOKENIZER = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")


def make_converter(do_ocr):
    # Same as the worker, except OCR on/off. Table structure stays on in both.
    options = PdfPipelineOptions(do_ocr=do_ocr)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


def chunks_of(converter, path):
    """Same steps as s3_main.read_document + make_chunks. Returns (chunks, seconds)."""
    started = time.monotonic()
    result = converter.convert(path)
    ResultPostprocessor(result, source=path).process()
    chunker = HybridChunker(tokenizer=TOKENIZER, max_tokens=512, merge_peers=True)
    chunks = [chunker.serialize(chunk=c) for c in chunker.chunk(dl_doc=result.document)]
    return chunks, time.monotonic() - started


def compare(path, ocr_on, ocr_off):
    on_chunks, on_seconds = chunks_of(ocr_on, path)
    off_chunks, off_seconds = chunks_of(ocr_off, path)

    same_position = sum(1 for a, b in zip(on_chunks, off_chunks) if a == b)
    on_words, off_words = " ".join(on_chunks).split(), " ".join(off_chunks).split()
    similarity = difflib.SequenceMatcher(None, on_words, off_words, autojunk=False).ratio()
    return {
        "file": path,
        "chunks_ocr_on": len(on_chunks),
        "chunks_ocr_off": len(off_chunks),
        "identical_chunks": same_position,
        "word_similarity": round(similarity, 4),
        "words_ocr_on": len(on_words),
        "words_ocr_off": len(off_words),
        "seconds_ocr_on": round(on_seconds, 1),
        "seconds_ocr_off": round(off_seconds, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--out", help="write the results as JSON to this file")
    args = parser.parse_args()

    ocr_on, ocr_off = make_converter(True), make_converter(False)
    # Warm-up: loads the Docling models in both converters, so the first file is not slower than the others
    chunks_of(ocr_on, args.files[0])
    chunks_of(ocr_off, args.files[0])

    rows = []
    for path in args.files:
        row = compare(path, ocr_on, ocr_off)
        rows.append(row)
        print(f"{os.path.basename(path)}: chunks {row['chunks_ocr_on']}/{row['chunks_ocr_off']}, "
              f"identical {row['identical_chunks']}, similarity {row['word_similarity']}, "
              f"time on {row['seconds_ocr_on']}s / off {row['seconds_ocr_off']}s")

    if args.out:
        with open(args.out, "w") as out:
            json.dump(rows, out, indent=2)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
