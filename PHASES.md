# PDF extraction and processing: phased plan

Source: the investigation report (PDF routing, SQS, cost). Nothing in this file is implemented unless its
status says so. We run one phase at a time. Each task states the file, the exact change, why, what it can
affect, and how it is verified. After each task we stop, explain the change, and wait for approval.

**Numbering:** this plan renumbers the investigation report. The report's "Phase 0" is Phase 1 here, so
"start with phase 1" means the blockers below.

## Rules for every phase

- One task at a time. Explain the change before editing. Wait for approval before the next task.
- No changes to MapReduce, SQS, or the extraction pipeline unless the phase says so.
- No new abstractions unless a task names one.
- Never print or copy secret values (`.env`, `.env.example`, `.env.prod`). Refer to them by variable name only.
- Run the existing tests after every code change: `uv run pytest -q` (currently 96 passing).
- Commit only after the diff has been shown and approved.

## Status

| Phase | Goal | Status |
|---|---|---|
| 1 | Blockers: image builds with all modules, no secrets in commits | Not started |
| 2 | Measure: can Docling skip OCR on digital PDFs without changing output? | Not started |
| 3 | Shadow mode: page router that logs its decisions, changes no output | Not started |
| 4 | Live routing: digital and scanned pages take different paths | Not started |
| 5 | Queue hardening: stuck jobs and DLQ visibility | Not started |
| 6 | Optional: Textract or Claude vision for scanned pages | Not started (only if Phase 2-3 data needs it) |

---

## Before Phase 1: commit the current work (needs your OK)

13 files are staged (828 insertions, 77 deletions). They are the MapReduce, cache, timing, handler and test
changes from earlier. Nothing new is changed here.

**Blocker:** `.env.example` is staged with a real OpenRouter key in place of the placeholder. It must not be
committed. The fix is to restore the placeholder line (`your-openrouter-key-here`) before committing, and
keep the other staged lines. This only touches a placeholder, so it is safe to do now. Key rotation stays with you.

Plan: restore the placeholder in `.env.example`, run the tests, show the file list and the diff summary,
commit only after your OK, with the attribution line from the system reminder.

---

## Phase 1: blockers

Goal: the Docker image starts, and no secret is committed.

### Task 1.1: Add the missing modules to the Dockerfile COPY line

- **File:** `ai/Dockerfile`, line 42.
- **Change:** the line `COPY s3_main.py db.py handler.py errors.py mapreduce.py openrouter.py ${LAMBDA_TASK_ROOT}/`
  gets `cache.py timing.py` added.
- **Why:** `s3_main.py` imports `cache` and `timing`. Without them the Lambda fails at cold start with
  `ModuleNotFoundError`.
- **Could affect:** only the image contents. No Python code changes. `.dockerignore` does not exclude either file.
- **Verify:** `grep` the line, then the build in Task 1.2 and the module check in Task 1.3.

### Task 1.2: Build the image

- **File:** none changed. Command: `docker build -t documind-ai:phase1 .` from `ai/`.
- **Why:** the Dockerfile change is only proven once the build passes.
- **Could affect:** local Docker disk (about 5 GB per image). The build takes 10–15 minutes.
- **Verify:** the build finishes. The built-in "build check" step passes (it runs Docling on `samples/small.pdf`).

### Task 1.3: Check that every module is inside the image

- **File:** none changed. Command: run the image with `python -c` and import each module.
- **Why:** a successful build doesn't prove the Lambda's import path works.
- **Could affect:** nothing; it runs in a throwaway container.
- **Verify:** `docker run --rm --entrypoint python documind-ai:phase1 -c "import handler, s3_main, cache, timing, mapreduce, errors, openrouter, db"`
  exits 0. Then `ls /var/task` shows `cache.py` and `timing.py`.

### Task 1.4: Restore the placeholder in `.env.example` and commit

- **File:** `ai/.env.example`, the `OPENROUTER_API_KEY` line only.
- **Change:** the value goes back to `your-openrouter-key-here`. Everything else stays as staged.
- **Why:** the key must not be committed. Other secrets in this repo are read from `.env` and are never committed.
- **Could affect:** anyone who copies `.env.example` to `.env` still has to fill in a key, as they did before.
- **Verify:** `git diff --cached -- .env.example` shows no `sk-or-` string. Then `uv run pytest -q` passes.
- **Gate:** commit only after you approve the file list and the diff summary.

## Phase 2: measure (planned, not started)

Goal: find out whether Docling can run with `do_ocr=False` on digital PDFs without changing the output.

- Task 2.1: write `scripts/compare_ocr.py` (new, not used by the worker) that converts a PDF twice and compares
  chunk text and word counts.
- Task 2.2: run it on a labelled set of digital PDFs (you provide the files).
- Task 2.3: decide from the results whether to continue.

## Phase 3: shadow mode (planned, not started)

Goal: a page router that logs its decision for each page, and changes no output.

- Task 3.1: new `extraction/router.py` with the deterministic rules (pdfinfo, per-page pdftotext word count).
- Task 3.2: log the route next to the Docling output. Compare on the labelled set.
- Task 3.3: tune thresholds against the labelled set.

## Phase 4: live routing (planned, not started)

Goal: digital pages take the fast path, scanned and complex pages stay on Docling.

- Task 4.1: add Poppler to the image (needs its own build check).
- Task 4.2: chunk normalizer, so every route produces the same `list[str]` with headings.
- Task 4.3: store an extractor version in the S3 chunk cache, so old cached chunks are not reused.

## Phase 5: queue hardening (planned, not started)

Goal: a killed Lambda doesn't leave a job stuck for 90 minutes; DLQ messages are visible.

- Task 5.1: set `SQS_VISIBILITY_TIMEOUT_SECONDS` to about 1000 (above the 900 s Lambda timeout) in `api/serverless.yml`.
- Task 5.2: add a CloudWatch alarm on the DLQ depth.

## Phase 6: optional (planned, not started)

- Textract or Claude vision for scanned pages, only if Phase 2–3 data shows scanned pages are the bottleneck.
