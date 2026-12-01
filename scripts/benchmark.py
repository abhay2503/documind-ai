"""
Local benchmark: run the real pipeline (Docling -> chunks -> Haiku map -> reduce) on local files and print
the stage timings of each one. Run it on the old and the new code with the SAME files and compare.

    uv run python scripts/benchmark.py samples/small.pdf samples/small.docx --out after.json
    uv run python scripts/benchmark.py big.pdf --reduce-model anthropic/claude-haiku-5.5   # try Haiku as reduce
    MAP_WORKERS=6 uv run python scripts/benchmark.py big.pdf

Needs the same .env as s3_main.py (OPENROUTER_API_KEY, S3_BUCKET_NAME...). It does NOT use S3 or PostgreSQL:
the file is read from disk. Local timings are not Lambda timings (different CPU, memory, network);
for Lambda use the TIMINGS log line and "Max Memory Used" in CloudWatch.
"""

import argparse
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

parser = argparse.ArgumentParser()
parser.add_argument("files", nargs="+")
parser.add_argument("--style", default="concise")
parser.add_argument("--reduce-model", help="sets OPENROUTER_REDUCE_MODEL for this run")
parser.add_argument("--out", help="write the results as JSON to this file")
args = parser.parse_args()

if args.reduce_model:
    os.environ["OPENROUTER_REDUCE_MODEL"] = args.reduce_model
os.environ.setdefault("S3_BUCKET_NAME", "benchmark-not-used")   # s3_main needs it at import; we never call S3

import s3_main  # noqa: E402
from timing import Timings  # noqa: E402

s3_main.load_models()   # loads Docling once: the load time is printed here

results = []
for path in args.files:
    timings = Timings()
    started = time.monotonic()
    with tempfile.TemporaryDirectory():
        with timings.stage("docling_convert"):       # local file: there is no S3 download
            doc = s3_main.read_document(path)
        with timings.stage("chunking"):
            chunks = s3_main.make_chunks(doc)
    summary = s3_main.summarize(chunks, args.style, timings=timings)
    row = {"file": path, "reduce_model": os.environ.get("OPENROUTER_REDUCE_MODEL", "default"),
           "map_workers": os.environ.get("MAP_WORKERS", "4"), **timings.as_dict(),
           "wall_seconds": round(time.monotonic() - started, 2), "summary": summary.model_dump()}
    results.append(row)
    print(f"\n== {path}: {row['wall_seconds']}s, {row.get('map_calls')} map calls, stages {row['stages']}, "
          f"peak {row['peak_rss_mb']} MB")

if args.out:
    with open(args.out, "w") as out:
        json.dump(results, out, indent=2)
    print(f"saved {args.out}")
