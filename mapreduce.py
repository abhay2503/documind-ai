"""
Summarize a document that is too big for ONE LLM request (map-reduce).

    chunks -> batches -> MAP: short notes per batch -> (shrink notes again if still big) -> REDUCE: final summary

Why: one request can only read so much, so we keep every request small and run the MAP calls in parallel.
There is NO local tokens-per-minute budget: the only application limit is concurrency (MAP_WORKERS).
Provider rate limits (429) and temporary errors (5xx, timeouts) are handled by retrying each call on its
own, so one slow call never makes the other workers wait.

This file has no model code: the caller passes functions in, so it can be tested without any model.
All numbers are estimates. Our chunker's tokenizer counts fewer tokens than the LLM's, so we add a safety factor.
"""

import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

from errors import DocumentTooLargeError

# ---------------------------------------------------------------
# Limits (tune here)
# ---------------------------------------------------------------
SAFETY_FACTOR = 1.3        # our tokenizer under-counts compared to the LLM's tokenizer
FINAL_MAX = 5000           # est. tokens: the most the FINAL call may read (also the "small document" limit)
MAP_BATCH_CEILING = max(1, int(os.environ.get("MAP_BATCH_CEILING", 8000)))   # est. tokens: most ONE map call may read
# How many map calls a document gets, by its total est. tokens (above the last row: MAX_MAP_CALLS).
# Small documents get few calls (less overhead); big ones get more, so the calls run in parallel.
MAP_CALL_TABLE = ((10_000, 2), (20_000, 4), (30_000, 6), (40_000, 8))
MAP_MAX_OUTPUT = 700       # most tokens a map call may write (notes + the model's own reasoning)
MAP_WORKERS = max(1, int(os.environ.get("MAP_WORKERS", 4)))   # map calls running at the same time (1 = one by one)
MAX_MAP_CALLS = 12         # most map calls per document (bounds cost and time; fits the 900 s Lambda timeout)
MAX_ROUNDS = 3             # how many times the notes may be shrunk again
MAX_RETRIES = 3            # per call, for 429 / 5xx / timeouts
RETRY_BASE_WAIT = 2.0      # seconds; doubles each retry (with jitter) when the provider gives no Retry-After
MAX_RETRY_WAIT = 60        # seconds; the longest single wait

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
# Exceptions without an HTTP status that mean "network problem / timeout" (matched by class name, so this
# file does not need to import openai or httpx: openai.APITimeoutError, httpx.ReadTimeout, TimeoutError...)
RETRYABLE_ERROR_NAMES = {"APITimeoutError", "APIConnectionError", "TimeoutException", "TransportError",
                         "TimeoutError", "ConnectionError"}


# ---------------------------------------------------------------
# Token estimates
# ---------------------------------------------------------------
def estimate_tokens(text, count_tokens):
    """count_tokens(text) -> int, from the chunker's tokenizer."""
    return int(max(count_tokens(text) * SAFETY_FACTOR, len(text) / 3))


def plan_map_calls(total_tokens):
    """How many map calls a document of total_tokens (est.) gets. MAX_MAP_CALLS is the hard upper limit."""
    if total_tokens <= FINAL_MAX:
        return 1
    for limit, calls in MAP_CALL_TABLE:
        if total_tokens <= limit:
            return calls
    return MAX_MAP_CALLS


def split_batches(texts, sizes, calls):
    """Split texts (document order kept, no text is cut) into at most `calls` groups of about equal size.
    Each text goes to the group where its middle falls on the token line, so the order never changes.
    Returns a list of (texts, est_tokens) pairs. sizes[i] is the est. tokens of texts[i]."""
    total = sum(sizes)
    calls = max(1, min(calls, len(texts)))
    groups = {}
    done = 0
    for text, size in zip(texts, sizes):
        index = min(calls - 1, int((done + size / 2) * calls / total)) if total else 0
        group = groups.setdefault(index, ([], 0))
        group[0].append(text)
        groups[index] = (group[0], group[1] + size)
        done += size
    return [groups[i] for i in sorted(groups)]


def make_batches(texts, sizes):
    """The map batches for texts: the call count comes from the document size (plan_map_calls), and is raised
    if needed so no call reads more than MAP_BATCH_CEILING. Returns a list of (texts, est_tokens) pairs."""
    total = sum(sizes)
    calls = max(plan_map_calls(total), -(-total // MAP_BATCH_CEILING))   # ceil(total / ceiling)
    return split_batches(texts, sizes, min(calls, MAX_MAP_CALLS))   # too big for 12 calls: summarize_large rejects it


# ---------------------------------------------------------------
# Retries: each call retries on its own (other workers keep going)
# ---------------------------------------------------------------
def is_retryable(error):
    """429, 500, 502, 503, 504 and network timeouts retry. Everything else (401, 400, bad model...) fails now."""
    status = getattr(error, "status_code", None)
    if status is not None:
        return status in RETRYABLE_STATUS
    return any(cls.__name__ in RETRYABLE_ERROR_NAMES for cls in type(error).__mro__)


def retry_wait(error, attempt):
    """Seconds to wait before retry number attempt+1: the provider's Retry-After, else exponential backoff + jitter."""
    try:
        return max(0.0, min(float(error.response.headers.get("retry-after")), MAX_RETRY_WAIT))
    except (AttributeError, TypeError, ValueError):
        pass
    delay = min(MAX_RETRY_WAIT, RETRY_BASE_WAIT * 2 ** attempt)
    return delay * (0.5 + random.random() / 2)   # 50-100% of the delay, so workers do not retry in lockstep


def describe(error):
    """Safe text for logs: the HTTP status or the error class. Never the message (it may hold document text)."""
    status = getattr(error, "status_code", None)
    return f"HTTP {status}" if status is not None else type(error).__name__


def call_with_retry(invoke, arg, label="call", sleep=time.sleep):
    """Run invoke(arg). Temporary errors are retried up to MAX_RETRIES times; permanent ones raise at once.
    Returns (result, retries_used). Only this thread waits while it backs off."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            return invoke(arg), attempt
        except Exception as error:
            if not is_retryable(error):
                print(f"  {label}: failed, not retrying ({describe(error)})")
                raise
            if attempt == MAX_RETRIES:
                print(f"  {label}: failed after {MAX_RETRIES} retries ({describe(error)})")
                raise
            wait = retry_wait(error, attempt)
            print(f"  {label}: {describe(error)}, retry {attempt + 1}/{MAX_RETRIES} in {wait:.1f}s")
            sleep(wait)


# ---------------------------------------------------------------
# The map-reduce itself
# ---------------------------------------------------------------
def summarize_large(texts, *, map_invoke, final_invoke, count_tokens, sleep=time.sleep, workers=None,
                    sizes=None, note_cache=None, stats=None):
    """
    texts         list of chunk texts, in document order
    map_invoke    f(text) -> notes (str)            one small LLM call
    final_invoke  f(notes_text) -> SummaryResult    the final structured call
    workers       map calls running at the same time (default MAP_WORKERS)
    sizes         est. tokens of each text, if the caller already has them (they are never counted twice)
    note_cache    optional: .get(round, number, text) -> notes or None, .put(round, number, text, notes)
                  A map call whose notes are cached is skipped (job recovery).
    stats         optional dict, filled with map_calls, map_seconds, reduce_seconds
    """
    stats = stats if stats is not None else {}
    stats.update(map_calls=0, map_seconds=0.0, reduce_seconds=0.0)
    pieces = list(texts)
    sizes = list(sizes) if sizes is not None else [estimate_tokens(t, count_tokens) for t in pieces]
    calls = 0

    for round_number in range(1, MAX_ROUNDS + 1):
        batches = make_batches(pieces, sizes)
        calls += len(batches)
        # Fail BEFORE spending minutes of calls on a document we cannot finish
        if calls > MAX_MAP_CALLS or any(tokens > MAP_BATCH_CEILING and len(group) > 1 for group, tokens in batches):
            raise DocumentTooLargeError(f"needs {calls} map calls (limit {MAX_MAP_CALLS})")

        print(f"map round {round_number}: {len(batches)} batches")
        stats["map_calls"] += len(batches)
        round_started = time.monotonic()

        def map_one(item):
            number, (group, _tokens) = item
            label = f"map r{round_number} {number}/{len(batches)}"
            text = "\n\n".join(group)
            cached = note_cache.get(round_number, number, text) if note_cache else None
            if cached is not None:
                print(f"  {label}: cached")
                return cached
            print(f"  {label}: start")
            started = time.monotonic()
            result, retries = call_with_retry(map_invoke, text, label, sleep)
            print(f"  {label}: done in {time.monotonic() - started:.1f}s, {retries} retries")
            if note_cache:
                note_cache.put(round_number, number, text, result)
            return result

        # At most `workers` calls run at once; the rest queue until a slot frees up.
        # pool.map returns the notes in batch order (they must stay in document order).
        pool = ThreadPoolExecutor(max_workers=max(1, min(workers or MAP_WORKERS, len(batches))))
        try:
            pieces = list(pool.map(map_one, enumerate(batches, 1)))
        finally:
            pool.shutdown(wait=True, cancel_futures=True)   # on an error, don't start the queued batches
        stats["map_seconds"] += time.monotonic() - round_started

        sizes = [estimate_tokens(p, count_tokens) for p in pieces]   # counted once: used for the check AND the next round
        if sum(sizes) <= FINAL_MAX:
            break
    else:
        raise DocumentTooLargeError("the notes are still too big after shrinking them")

    print("reduce: final summary")
    started = time.monotonic()
    result, _ = call_with_retry(final_invoke, "\n\n".join(pieces), "reduce", sleep)
    stats["reduce_seconds"] = time.monotonic() - started
    return result
