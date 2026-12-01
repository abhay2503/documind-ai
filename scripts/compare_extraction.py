"""
Phase 4 (not used by the worker): run the Docling path and the digital text path on the same PDFs, and save
both chunk counts and both summaries, so they can be compared side by side.

    uv run python scripts/compare_extraction.py samples/small.pdf --style concise --out scripts/extraction_compare.json

Needs the same .env as s3_main.py (OPENROUTER_API_KEY). Summaries are real LLM calls (small cost per file).
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import extraction_text  # noqa: E402
import s3_main  # noqa: E402

os.environ.setdefault("S3_BUCKET_NAME", "compare-not-used")

parser = argparse.ArgumentParser()
parser.add_argument("files", nargs="+")
parser.add_argument("--style", default="concise")
parser.add_argument("--out")
args = parser.parse_args()

s3_main.load_models()
results = []
for path in args.files:
    docling_chunks = s3_main.make_chunks(s3_main.read_document(path))
    text_chunks = extraction_text.extract_text_chunks(path)
    row = {
        "file": os.path.basename(path),
        "docling": {"chunks": len(docling_chunks), "words": sum(len(c.split()) for c in docling_chunks)},
        "text": {"chunks": len(text_chunks), "words": sum(len(c.split()) for c in text_chunks)},
    }
    row["docling"]["summary"] = s3_main.summarize(docling_chunks, args.style).model_dump()
    row["text"]["summary"] = s3_main.summarize(text_chunks, args.style).model_dump()
    results.append(row)
    print(f"== {row['file']}: docling {row['docling']['chunks']} chunks / {row['docling']['words']} words, "
          f"text {row['text']['chunks']} chunks / {row['text']['words']} words")

if args.out:
    with open(args.out, "w") as out:
        json.dump(results, out, indent=2)
    print(f"saved {args.out}")
