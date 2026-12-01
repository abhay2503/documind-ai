# PDF processing: phased plan (working file, not committed)

We run one phase at a time. Each task says which file changes, what changes, why, and how we check it.
After each phase we stop, explain the change, and wait for approval.

## Decision

**Don't make Docling faster for every document. Stop calling it when we don't need it.**
Digital PDFs take a fast text path (Poppler `pdftotext`). Docling runs only for scanned pages and complex layouts.
Docling stays in the project.

Why: Docling is about 3.5 min for a 5-page digital PDF on Lambda. OCR is not the cost (tested: 4 digital PDFs gave identical
chunks with OCR on and off), so tuning Docling would not fix it. `pdftotext` takes milliseconds.

## Fixed rules (do not change)

- Summary output, prompts, JSON schema and business logic stay exactly as they are.
- MapReduce is not modified. Its input is the same as today: a list of chunk texts.
- Final summary stays as it is (Qwen via OpenRouter, with the same schema).
- No LLM classifier, no Semantic Router, no AI agent.
- No new infrastructure (no upload Lambda, no S3 event trigger).

## Known issues

| Issue | Status |
|---|---|
| Worker failed at startup (10 s limit) | Fixed in Phase 1 (commit `af59bde`) |
| First start after each deploy can time out at 10 s; Lambda retries and the retry works | Accepted. Revisit with provisioned concurrency only if it hurts users |
| Stuck job waits about 90 min after a Lambda kill (SQS visibility 5400 s) | Phase 5 |
| Docling slow on digital PDFs (about 3.5 min for 5 pages) | Solved by routing (Phases 2–4), not by tuning Docling |

## Status

| Phase | Goal | Status |
|---|---|---|
| 1 | Worker runs in AWS (image fixed, lazy model load, 3008 MB) | Done (`62fd239`, `af59bde`) |
| 2 | Inspection module: decide per page, deterministic rules | Done (`pdf_inspection.py`, 16 tests; not committed) |
| 3 | Digital text path behind a flag (default off), same chunk format | Not started |
| 4 | Verify: same summary from both paths on the test PDFs | Not started |
| 5 | Turn it on: Poppler in the image, deploy | Not started |
| 6 | Queue hardening (visibility timeout, DLQ alarm) | Not started |

---

## Phase 2: inspection module

Goal: one reusable module that looks at a PDF and returns, for each page, `digital`, `scanned` or `complex`, plus an
overall route for the document. Uncertain cases go to Docling (the fallback).

| Task | File | Change | Check |
|---|---|---|---|
| 2.1 | `pdf_inspection.py` (new, top level like the other modules) | `inspect_pdf(path)` runs `pdfinfo` and `pdftotext` per page. Returns page count, words per page, images per page, and a route per page | Unit tests on the sample PDFs |
| 2.2 | `pdf_inspection.py` | Rules: a page is `digital` if it has enough real words (not only numbers, headers or footers) and no large image covering it; `scanned` if it has almost no text but images; `complex` if table-like layout is detected (simple heuristic, tested); otherwise `uncertain` | Test set below |
| 2.3 | `pdf_inspection.py` | Document route: `text` only if every page is `digital`; otherwise `docling` (mixed and uncertain documents go to Docling for now) | Test set below |
| 2.4 | `tests/test_pdf_inspection.py` (new) | Tests for each rule and the document route | `uv run pytest -q` |

Threshold rule: no threshold is accepted without a test. Each threshold is written down with the file that
justified it (the test set).

Test set: the 4 digital PDFs we have (`samples/small.pdf` and the 3 session 4 PDFs), plus any scanned, table-heavy and
mixed PDFs you provide. The 4 digital ones must all come out `text`.

## Phase 3: digital text path (behind a flag)

Goal: `pdftotext`-based extraction for `text` documents, producing chunks in the same format as today
(`list[str]`, each chunk starts with its headings).

| Task | File | Change | Check |
|---|---|---|---|
| 3.1 | `extraction_text.py` (new) | Runs `pdftotext -layout` per page; removes repeated headers and footers and bare page numbers; splits into chunks of about 512 tokens by paragraph | Chunks look right on the 4 digital PDFs |
| 3.2 | `s3_main.py` (`extract_chunks`) | If env `EXTRACTION_ROUTER=on` and the document route is `text`, use 3.1; otherwise the current Docling path. Default: off | Same result with flag off as before |
| 3.3 | `Dockerfile` | Copy `pdf_inspection.py` and `extraction_text.py` into the image (the same mistake as Phase 1: missing modules fail at startup) | Module import check inside the image |

**Open decision (before 3.1):** digital PDFs have no heading structure from `pdftotext`. The summarizer's prompt says
chunks start with their section headings. Options:
- **A:** `pdftotext` text, chunks start with the page number ("Page 3"). Simplest. Headings are lost, so the
  summary may be less structured. Must be checked in Phase 4.
- **B:** Detect headings from font size in `pdftotext -bbox` output. More work, closer to the current output.

I recommend A first, check the result in Phase 4, and add B only if the summaries are worse.

## Phase 4: verify before turning it on

Goal: same summary from both paths, or a clear reason to accept the difference.

| Task | File | Change | Check |
|---|---|---|---|
| 4.1 | `scripts/compare_extraction.py` (new, not used by the worker) | Runs the Docling path and the text path on each test PDF and writes both chunk lists and both summaries to JSON | Runs on all test PDFs |
| 4.2 | none | We compare the summaries side by side (you read them) | Your decision |

If the text path is worse on structure but still correct, we accept it. If it invents or drops facts, we fix Phase 3 first.

## Phase 5: turn it on

Goal: the router is live in AWS.

| Task | File | Change | Check |
|---|---|---|---|
| 5.1 | `Dockerfile` | Install Poppler (`pdftotext`, `pdfinfo`) in the image. Check the base image's package manager first | `pdftotext -v` runs in the image |
| 5.2 | `deploy.sh` | Set `EXTRACTION_ROUTER=on` in the Lambda environment (keep it switchable) | Deploy, then one real job |
| 5.3 | `s3_main.py` (`JobCache`) | Store an extraction version with cached chunks, so old chunks from Docling are not used by the new path (and the reverse) | Test: changing the version re-extracts |

Rollback: set `EXTRACTION_ROUTER=off` and redeploy the config. No code change needed.

## Phase 6: queue hardening (small, independent)

| Task | File | Change | Check |
|---|---|---|---|
| 6.1 | `api/serverless.yml` | `SQS_VISIBILITY_TIMEOUT_SECONDS` default 5400 → 1000 (must stay above the 900 s Lambda timeout) | Node API deploy |
| 6.2 | AWS CloudWatch | Alarm when the DLQ has any message | Test message triggers it |

## Not planned

- Textract and Claude Vision for scanned pages. Scanned pages stay on Docling (with OCR). Revisit only if scanned files
  are common in your data and the Docling result is poor.
- Per-page mixing inside one document. Mixed documents go to Docling as a whole for now. Revisit after Phase 5 if
  mixed files are common.
