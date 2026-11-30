"""Map-reduce logic with fake map/final functions: provider independent, no model at all."""

import threading
import time

import pytest

import mapreduce
from errors import DocumentTooLargeError
from mapreduce import (
    FINAL_MAX,
    MAP_BATCH_CEILING,
    MAX_MAP_CALLS,
    MAX_RETRIES,
    call_with_retry,
    retry_wait,
    make_batches,
    plan_map_calls,
    split_batches,
    summarize_large,
)


def count_words(text):
    return len(text.split())


def chunk(words):
    return " ".join(["word"] * words)


def parts(n, per_call=4000):
    """n texts named part0..part{n-1}, each ~per_call est. tokens (a text's size is its length / 3, see estimate_tokens).
    Used with n in the call table (4, 6, 12) the document gets exactly n map calls, one text each."""
    return [f"part{i} " + chunk(int(per_call * 3 / 5)) for i in range(n)]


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
    texts = [f"part{i} " + chunk(1000) for i in range(4)]     # ~6,700 est. tokens: the table gives 2 map calls
    mapped, reduced = [], []

    def map_invoke(text):
        mapped.append(text)
        return "notes for " + text.split()[0]

    def final_invoke(notes):
        reduced.append(notes)
        return {"summary": "done"}

    assert run(texts, map_invoke, final_invoke) == {"summary": "done"}
    assert len(mapped) == 2                      # 2 map calls, not one per chunk
    assert [m.split()[0] for m in mapped] == ["part0", "part2"]        # each call reads consecutive chunks, in order
    assert all(f"part{i}" in " ".join(mapped) for i in range(4))
    assert reduced == ["notes for part0\n\nnotes for part2"]


def test_limits_are_unchanged():
    assert (FINAL_MAX, MAX_MAP_CALLS) == (5000, 12)                  # the 12-call limit must never change
    assert MAP_BATCH_CEILING == 8000


def test_too_many_map_calls_fails_before_calling_the_model():
    texts = [chunk(MAP_BATCH_CEILING)] * (MAX_MAP_CALLS + 1)
    calls = []
    with pytest.raises(DocumentTooLargeError):
        run(texts, calls.append, calls.append)
    assert calls == []


def test_notes_that_stay_too_big_raise_document_too_large():
    texts = [chunk(1000)] * 3
    with pytest.raises(DocumentTooLargeError):
        run(texts, lambda text: chunk(FINAL_MAX), lambda notes: "never")


def test_reduce_gets_the_notes_and_returns_its_result_unchanged():
    seen = []
    result = run(parts(4), lambda text: "n", lambda notes: seen.append(notes) or {"s": 1})
    assert result == {"s": 1} and seen == ["n\n\nn\n\nn\n\nn"]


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
    texts = parts(6)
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
    texts = parts(6)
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
    assert out["r"] == "n0\n\nn1\n\nn2\n\nn3\n\nn4\n\nn5"


def test_never_more_than_the_workers_active_even_with_many_batches():
    texts = parts(12)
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
    texts = parts(4)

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
    texts = parts(12)                                 # ~48k tokens in total: the old limiter would wait minutes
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
    texts = parts(4)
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
    texts = parts(4)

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
    texts = [secret + " " + chunk(2700)] * 2           # ~9,000 est. tokens: 2 map calls
    run(texts, flaky(HttpError(429), result="notes"), lambda n: n, workers=1)
    out = capsys.readouterr().out
    assert "map r1 1/2: start" in out and "done in" in out and "retry 1/3" in out and "HTTP 429" in out
    assert secret not in out


# ---------------------------------------------------------------
# Dynamic map calls: the call count follows the document size
# ---------------------------------------------------------------
@pytest.mark.parametrize("tokens, calls", [
    (1, 1), (5_000, 1), (5_001, 2), (10_000, 2), (10_001, 4), (20_000, 4), (20_001, 6),
    (30_000, 6), (30_001, 8), (40_000, 8), (40_001, 12), (500_000, 12),
])
def test_call_count_follows_the_table(tokens, calls):
    assert plan_map_calls(tokens) == calls


def test_the_call_count_never_exceeds_the_limit():
    assert max(plan_map_calls(t) for t in range(0, 2_000_000, 997)) == MAX_MAP_CALLS == 12


def test_split_keeps_order_never_cuts_a_text_and_gives_at_most_n_groups():
    texts = [f"t{i}" for i in range(23)]
    sizes = [100 + (i * 37) % 90 for i in range(23)]
    for calls in (1, 2, 4, 6, 8, 12):
        groups = split_batches(texts, sizes, calls)
        assert 1 <= len(groups) <= calls
        assert [t for group, _ in groups for t in group] == texts                 # same texts, same order
        assert [tokens for _, tokens in groups] == [sum(sizes[texts.index(t)] for t in g) for g, _ in groups]


def test_split_is_roughly_even():
    texts, sizes = [f"t{i}" for i in range(40)], [500] * 40
    groups = split_batches(texts, sizes, 4)
    assert [len(g) for g, _ in groups] == [10, 10, 10, 10]


def test_a_text_is_never_split_even_if_it_is_bigger_than_a_group():
    groups = split_batches(["big", "a", "b"], [9000, 10, 10], 3)
    assert [g for g, _ in groups][0] == ["big"]


def test_batches_follow_the_table_for_real_texts():
    for n in (4, 6, 12):
        texts = parts(n)
        sizes = [mapreduce.estimate_tokens(t, count_words) for t in texts]
        assert len(make_batches(texts, sizes)) == n


def test_a_small_document_over_the_direct_limit_gets_two_calls_not_many():
    texts = [chunk(500)] * 10                          # ~8,300 est. tokens in 10 small chunks
    calls = []
    run(texts, lambda t: calls.append(t) or "n", lambda n: n)
    assert len(calls) == 2


def test_the_ceiling_raises_the_call_count_but_never_past_the_limit(monkeypatch):
    monkeypatch.setattr(mapreduce, "MAP_BATCH_CEILING", 2000)
    texts = [chunk(300)] * 40                          # ~20,000 est. tokens: the table alone would give 4 calls
    sizes = [mapreduce.estimate_tokens(t, count_words) for t in texts]
    batches = make_batches(texts, sizes)
    assert len(batches) == 10 and all(tokens <= 2000 for _, tokens in batches)


def test_a_document_too_big_for_12_calls_is_rejected_before_any_call():
    texts = [chunk(1000)] * 100                        # ~167k est. tokens > 12 calls x 8,000
    calls = []
    with pytest.raises(DocumentTooLargeError):
        run(texts, calls.append, calls.append)
    assert calls == []


def test_tokens_are_counted_once_per_chunk_in_the_first_round():
    texts = parts(6)
    counted = []
    summarize_large(texts, map_invoke=lambda t: "n", final_invoke=lambda n: n,
                    count_tokens=lambda t: counted.append(t) or len(t.split()), sleep=lambda s: None)
    assert [c for c in counted if c.startswith("part")].__len__() == 6          # not 12 or 18


def test_given_sizes_are_not_counted_again():
    texts = parts(4)
    counted = []
    summarize_large(texts, map_invoke=lambda t: "n", final_invoke=lambda n: n,
                    count_tokens=lambda t: counted.append(t) or 1, sleep=lambda s: None, sizes=[4000] * 4)
    assert not [c for c in counted if c.startswith("part")]


def test_stats_report_the_calls_and_times():
    stats = {}
    run(parts(4), lambda t: "n", lambda n: n, stats=stats)
    assert stats["map_calls"] == 4 and stats["map_seconds"] >= 0 and stats["reduce_seconds"] >= 0


class DictCache:
    def __init__(self, notes=None):
        self.notes, self.puts = dict(notes or {}), []

    def get(self, round_number, number, text):
        return self.notes.get((round_number, number, text))

    def put(self, round_number, number, text, notes):
        self.puts.append((round_number, number))
        self.notes[(round_number, number, text)] = notes


def test_cached_notes_skip_the_map_call_and_new_notes_are_saved():
    texts = parts(4)
    first_batch = "\n\n".join(texts[:1])
    cache = DictCache({(1, 1, first_batch): "cached"})
    called = []
    result = run(texts, lambda t: called.append(t.split()[0]) or "n", lambda n: n, note_cache=cache)
    assert result == "cached\n\nn\n\nn\n\nn"
    assert called == ["part1", "part2", "part3"] or sorted(called) == ["part1", "part2", "part3"]
    assert sorted(cache.puts) == [(1, 2), (1, 3), (1, 4)]
