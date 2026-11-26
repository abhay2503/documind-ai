"""Map-reduce logic with fake map/final functions: provider independent, no model at all."""

import threading
import time

import pytest

import mapreduce
from errors import DocumentTooLargeError
from mapreduce import (
    FINAL_MAX,
    MAP_BATCH_MAX,
    MAX_MAP_CALLS,
    MAX_RETRIES,
    call_with_retry,
    retry_wait,
    summarize_large,
)


def count_words(text):
    return len(text.split())


def chunk(words):
    return " ".join(["word"] * words)


def run(texts, map_invoke, final_invoke, **options):
    return summarize_large(texts, map_invoke=map_invoke, final_invoke=final_invoke,
                           count_tokens=count_words, sleep=lambda seconds: None, **options)


class HttpError(Exception):
    """Looks like the OpenAI SDK's APIStatusError: .status_code and .response.headers."""

    def __init__(self, status, retry_after=None):
        super().__init__(f"http {status}")
        self.status_code = status
        headers = {"retry-after": retry_after} if retry_after else {}
        self.response = type("Response", (), {"headers": headers})()


class APITimeoutError(Exception):
    """Same class name as openai.APITimeoutError (no status code)."""


def flaky(*failures, result="ok"):
    """A function that raises each failure in turn, then returns result. Counts its calls."""
    pending, calls = list(failures), []

    def invoke(arg):
        calls.append(arg)
        if pending:
            raise pending.pop(0)
        return result

    invoke.calls = calls
    return invoke


# ---------------------------------------------------------------
# Existing behaviour (map -> reduce, document size protection)
# ---------------------------------------------------------------
def test_map_then_reduce_in_document_order():
    texts = [f"part{i} " + chunk(1000) for i in range(4)]
    mapped, reduced = [], []

    def map_invoke(text):
        mapped.append(text)
        return "notes for " + text.split()[0]

    def final_invoke(notes):
        reduced.append(notes)
        return {"summary": "done"}

    assert run(texts, map_invoke, final_invoke) == {"summary": "done"}
    assert len(mapped) == 4                      # 1000 words * 1.3 -> one chunk per batch
    assert reduced == ["notes for part0\n\nnotes for part1\n\nnotes for part2\n\nnotes for part3"]


def test_limits_are_unchanged():
    assert (MAP_BATCH_MAX, FINAL_MAX, MAX_MAP_CALLS) == (3000, 5000, 12)


def test_too_many_map_calls_fails_before_calling_the_model():
    texts = [chunk(MAP_BATCH_MAX)] * (MAX_MAP_CALLS + 1)
    calls = []
    with pytest.raises(DocumentTooLargeError):
        run(texts, calls.append, calls.append)
    assert calls == []


def test_notes_that_stay_too_big_raise_document_too_large():
    texts = [chunk(1000)] * 3
    with pytest.raises(DocumentTooLargeError):
        run(texts, lambda text: chunk(FINAL_MAX), lambda notes: "never")


def test_reduce_gets_the_notes_and_returns_its_result_unchanged():
    texts = [chunk(1000)] * 2
    seen = []
    result = run(texts, lambda text: "n", lambda notes: seen.append(notes) or {"s": 1})
    assert result == {"s": 1} and seen == ["n\n\nn"]


# ---------------------------------------------------------------
# Concurrency: MAP_WORKERS
# ---------------------------------------------------------------
class Gate:
    """map_invoke that blocks until released, and records how many calls are active at once."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active = self.peak = 0
        self.started = []                 # in start order
        self.release = threading.Event()
        self.started_event = threading.Semaphore(0)

    def __call__(self, text):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.started.append(text.split()[0])
        self.started_event.release()
        assert self.release.wait(5)
        with self.lock:
            self.active -= 1
        return "n" + text.split()[0][-1]


def start_in_background(texts, gate, workers):
    out = {}

    def target():
        out["result"] = run(texts, gate, lambda notes: notes, workers=workers)

    thread = threading.Thread(target=target)
    thread.start()
    return thread, out


def wait_started(gate, count):
    for _ in range(count):
        assert gate.started_event.acquire(timeout=5)


def test_four_map_calls_run_at_the_same_time_and_a_fifth_waits_for_a_free_slot():
    texts = [f"part{i} " + chunk(1000) for i in range(6)]
    gate = Gate()
    thread, out = start_in_background(texts, gate, workers=4)

    wait_started(gate, 4)
    time.sleep(0.2)                                   # give a (wrong) fifth call time to start
    assert gate.active == 4 and len(gate.started) == 4

    gate.release.set()                                # slots free up -> batches 5 and 6 start
    thread.join(5)
    assert len(gate.started) == 6
    assert gate.peak == 4                             # never more than 4 at once


def test_a_fifth_call_starts_as_soon_as_one_slot_frees():
    texts = [f"part{i} " + chunk(1000) for i in range(5)]
    first_done, release_rest = threading.Event(), threading.Event()
    started, lock = [], threading.Lock()

    def map_invoke(text):
        name = text.split()[0]
        with lock:
            started.append(name)
        if name == "part0":
            first_done.set()                          # finishes immediately
            return "n0"
        assert release_rest.wait(5)
        return "n" + name[-1]

    out = {}
    thread = threading.Thread(target=lambda: out.update(r=run(texts, map_invoke, lambda n: n, workers=4)))
    thread.start()
    assert first_done.wait(5)
    deadline = time.time() + 5
    while "part4" not in started and time.time() < deadline:
        time.sleep(0.01)
    assert "part4" in started                          # started while parts 1-3 are still running
    release_rest.set()
    thread.join(5)
    assert out["r"] == "n0\n\nn1\n\nn2\n\nn3\n\nn4"


def test_never_more_than_the_workers_active_even_with_many_batches():
    texts = [f"part{i} " + chunk(1000) for i in range(10)]
    active, peak, lock = 0, 0, threading.Lock()

    def map_invoke(text):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.03)
        with lock:
            active -= 1
        return "n"

    run(texts, map_invoke, lambda notes: notes, workers=4)
    assert 1 < peak <= 4


def test_map_workers_default_is_four():
    assert mapreduce.MAP_WORKERS == 4


def test_results_keep_batch_order_even_when_later_calls_finish_first():
    texts = [f"part{i} " + chunk(1000) for i in range(4)]

    def map_invoke(text):
        index = int(text.split()[0][-1])
        time.sleep(0.15 - index * 0.04)              # part0 is the slowest, part3 the fastest
        return f"n{index}"

    assert run(texts, map_invoke, lambda notes: notes, workers=4) == "n0\n\nn1\n\nn2\n\nn3"


# ---------------------------------------------------------------
# No tokens-per-minute pacing any more
# ---------------------------------------------------------------
def test_there_is_no_tpm_limiter():
    for name in ("RateLimiter", "paced_call", "TPM_BUDGET", "WINDOW_SECONDS"):
        assert not hasattr(mapreduce, name)


def test_huge_requests_are_never_delayed_by_a_token_budget(monkeypatch):
    monkeypatch.setenv("TPM_BUDGET", "7000")          # the old setting is ignored
    sleeps = []
    texts = [chunk(MAP_BATCH_MAX // 2)] * 8           # ~30k tokens in total: the old limiter would wait minutes
    summarize_large(texts, map_invoke=lambda t: "n", final_invoke=lambda n: n,
                    count_tokens=count_words, sleep=sleeps.append)
    assert sleeps == []


# ---------------------------------------------------------------
# Retries
# ---------------------------------------------------------------
def test_429_is_retried():
    invoke, sleeps = flaky(HttpError(429)), []
    assert call_with_retry(invoke, "x", sleep=sleeps.append) == ("ok", 1)
    assert len(invoke.calls) == 2 and len(sleeps) == 1


def test_retry_after_header_is_respected():
    sleeps = []
    call_with_retry(flaky(HttpError(429, retry_after="7")), "x", sleep=sleeps.append)
    assert sleeps == [7.0]


def test_retry_after_is_capped():
    sleeps = []
    call_with_retry(flaky(HttpError(429, retry_after="9999")), "x", sleep=sleeps.append)
    assert sleeps == [mapreduce.MAX_RETRY_WAIT]


def test_without_retry_after_the_wait_grows_exponentially_with_jitter():
    error = HttpError(429)
    for attempt, base in enumerate([2, 4, 8]):
        waits = {retry_wait(error, attempt) for _ in range(50)}
        assert all(base * 0.5 <= w <= base for w in waits)
        assert len(waits) > 1                          # jitter: not always the same number


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_5xx_is_retried(status):
    invoke = flaky(HttpError(status))
    assert call_with_retry(invoke, "x", sleep=lambda s: None) == ("ok", 1)


def test_network_timeout_is_retried():
    invoke = flaky(APITimeoutError("timed out"), TimeoutError("again"))
    assert call_with_retry(invoke, "x", sleep=lambda s: None) == ("ok", 2)


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 413, 422])
def test_permanent_errors_are_not_retried(status):
    invoke, sleeps = flaky(HttpError(status)), []
    with pytest.raises(HttpError):
        call_with_retry(invoke, "x", sleep=sleeps.append)
    assert len(invoke.calls) == 1 and sleeps == []


def test_unknown_errors_are_not_retried():
    invoke = flaky(ValueError("bug"))
    with pytest.raises(ValueError):
        call_with_retry(invoke, "x", sleep=lambda s: None)
    assert len(invoke.calls) == 1


def test_retries_are_bounded():
    invoke = flaky(*[HttpError(429)] * 10)
    with pytest.raises(HttpError):
        call_with_retry(invoke, "x", sleep=lambda s: None)
    assert len(invoke.calls) == MAX_RETRIES + 1 == 4


def test_a_429_in_one_worker_does_not_make_the_others_wait():
    texts = [f"part{i} " + chunk(1000) for i in range(4)]
    done_times, lock = {}, threading.Lock()
    start = time.monotonic()
    retried = threading.Event()

    def map_invoke(text):
        name = text.split()[0]
        if name == "part2" and not retried.is_set():
            retried.set()
            raise HttpError(429, retry_after="1")
        with lock:
            done_times[name] = time.monotonic() - start
        return "n" + name[-1]

    result = summarize_large(texts, map_invoke=map_invoke, final_invoke=lambda n: n,
                             count_tokens=count_words, workers=4, sleep=time.sleep)
    assert result == "n0\n\nn1\n\nn2\n\nn3"
    assert max(done_times["part0"], done_times["part1"], done_times["part3"]) < 0.5   # did not wait
    assert done_times["part2"] >= 1.0                                                  # waited its Retry-After


def test_one_permanently_failed_map_call_fails_the_document_and_nothing_is_dropped():
    texts = [f"part{i} " + chunk(1000) for i in range(4)]

    def map_invoke(text):
        if text.startswith("part1"):
            raise HttpError(401)
        return "n"

    reduced = []
    with pytest.raises(HttpError) as caught:
        run(texts, map_invoke, reduced.append, workers=4)
    assert caught.value.status_code == 401
    assert reduced == []                               # the reduce step never ran on partial notes


def test_map_call_that_keeps_failing_with_429_fails_the_document():
    texts = [chunk(1000)] * 2
    with pytest.raises(HttpError):
        run(texts, flaky(*[HttpError(429)] * 20), lambda n: n, workers=2)


def test_reduce_call_is_retried_too():
    texts = [chunk(1000)] * 2
    final = flaky(HttpError(503), result={"summary": "done"})
    assert run(texts, lambda t: "n", final) == {"summary": "done"}
    assert len(final.calls) == 2


def test_logs_never_contain_document_text_or_secrets(capsys):
    secret = "TOPSECRET-DOCUMENT-TEXT"
    texts = [secret + " " + chunk(1000)] * 2
    run(texts, flaky(HttpError(429), result="notes"), lambda n: n, workers=1)
    out = capsys.readouterr().out
    assert "map r1 1/2: start" in out and "done in" in out and "retry 1/3" in out and "HTTP 429" in out
    assert secret not in out
