"""handler.handle_record with fakes: no database, no model."""

import sys
import types

import pytest

# handler imports s3_main (loads Docling models) and db (PostgreSQL): replace both with fakes
fake_s3_main = types.ModuleType("s3_main")
fake_s3_main.process = lambda *a, **k: None
fake_s3_main.cleanup_cache = lambda job_id: True
fake_db = types.ModuleType("db")
sys.modules["s3_main"], sys.modules["db"] = fake_s3_main, fake_db

import handler  # noqa: E402
from errors import SERVICE_UNAVAILABLE  # noqa: E402

JOB, DOC = "job_" + "a" * 32, "doc_" + "b" * 32
RECORD = {"messageId": "m1", "body": f'{{"jobId": "{JOB}", "documentId": "{DOC}"}}',
          "attributes": {"ApproximateReceiveCount": "1"}}


class PaymentRequired(Exception):
    status_code = 402


@pytest.fixture
def calls(monkeypatch):
    log = []
    monkeypatch.setattr(handler.db, "get_job", lambda j: {"document_id": DOC, "status": "queued",
                                                          "s3_key": "k.pdf", "summary_style": "concise"}, raising=False)
    monkeypatch.setattr(handler.db, "start_job", lambda j: True, raising=False)
    monkeypatch.setattr(handler.db, "fail_job", lambda j, code, msg: log.append(("fail", code)), raising=False)
    monkeypatch.setattr(handler.db, "release_job", lambda j: log.append(("release",)), raising=False)
    monkeypatch.setattr(handler.db, "complete_job", lambda j, r: log.append(("complete",)), raising=False)
    return log


def boom(error):
    def process(*args, **kwargs):
        raise error
    return process


def test_there_is_exactly_one_attempt():
    assert handler.MAX_ATTEMPTS == 1


def test_a_failed_job_is_marked_failed_at_once_and_not_requeued(calls, monkeypatch):
    monkeypatch.setattr(handler, "process", boom(RuntimeError("temporary-looking error")))
    handler.handle_record(RECORD)                     # returns normally -> SQS deletes the message
    assert calls == [("fail", "PROCESSING_FAILED")]   # never "release" (back to queued)


def test_out_of_credits_gives_a_clear_failure_not_a_retry(calls, monkeypatch):
    monkeypatch.setattr(handler, "process", boom(PaymentRequired("402")))
    handler.handle_record(RECORD)
    assert calls == [("fail", SERVICE_UNAVAILABLE.code)]


@pytest.fixture
def events(calls, monkeypatch):
    """calls + the cleanup calls, in one ordered list."""
    monkeypatch.setattr(handler, "cleanup_cache", lambda job: calls.append(("cleanup", job)))
    return calls


class Summary:
    def model_dump(self):
        return {"summary": "x"}


def test_the_cache_is_deleted_only_after_the_job_is_completed(events, monkeypatch):
    seen = {}
    monkeypatch.setattr(handler, "process", lambda key, style, job_id=None, timings=None:
                        seen.update(job_id=job_id) or Summary())
    handler.handle_record(RECORD)
    assert seen["job_id"] == JOB                          # the cache is switched on for this job
    assert events == [("complete",), ("cleanup", JOB)]    # complete first, cleanup after


def test_the_cache_is_kept_when_processing_fails(events, monkeypatch):
    monkeypatch.setattr(handler, "process", boom(RuntimeError("x")))
    handler.handle_record(RECORD)
    assert events == [("fail", "PROCESSING_FAILED")]      # no cleanup: a retry can reuse the cache


def test_the_cache_is_kept_when_saving_the_result_fails(events, monkeypatch):
    monkeypatch.setattr(handler, "process", lambda *a, **k: Summary())

    def broken_complete(job, result):
        raise ConnectionError("PostgreSQL is down")

    monkeypatch.setattr(handler.db, "complete_job", broken_complete)
    with pytest.raises(ConnectionError):
        handler.handle_record(RECORD)                     # SQS will deliver the message again
    assert events == []                                   # nothing deleted: the retry reuses the cache


def test_a_duplicate_of_a_completed_job_only_sweeps_the_cache(events, monkeypatch):
    monkeypatch.setattr(handler.db, "get_job", lambda j: {"document_id": DOC, "status": "completed",
                                                          "s3_key": "k.pdf", "summary_style": "concise"})
    monkeypatch.setattr(handler, "process", boom(AssertionError("must not process again")))
    handler.handle_record(RECORD)
    assert events == [("cleanup", JOB)]


def test_a_duplicate_of_a_failed_job_does_nothing(events, monkeypatch):
    monkeypatch.setattr(handler.db, "get_job", lambda j: {"document_id": DOC, "status": "failed",
                                                          "s3_key": "k.pdf", "summary_style": "concise"})
    handler.handle_record(RECORD)
    assert events == []


def test_a_job_another_worker_already_started_is_left_alone(events, monkeypatch):
    monkeypatch.setattr(handler.db, "start_job", lambda j: False)
    monkeypatch.setattr(handler, "process", boom(AssertionError("must not process")))
    handler.handle_record(RECORD)
    assert events == []
