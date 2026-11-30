"""cache.JobCache with a fake S3 client: no network."""

import json

import pytest
from botocore.exceptions import ClientError

from cache import DELETE_BATCH, JobCache

JOB = "job_" + "a" * 32
OTHER = "job_" + "b" * 32


def client_error(code, operation="Op"):
    return ClientError({"Error": {"Code": code, "Message": "x"}}, operation)


class FakeS3:
    def __init__(self, page_size=1000):
        self.objects, self.page_size = {}, page_size
        self.fail_delete_keys, self.fail_delete_call = set(), False
        self.delete_calls, self.fail_get = [], None

    def put_object(self, Bucket, Key, Body, ContentType=None):
        self.objects[Key] = Body

    def get_object(self, Bucket, Key):
        if self.fail_get:
            raise self.fail_get
        if Key not in self.objects:
            raise client_error("NoSuchKey")
        body = self.objects[Key]
        return {"Body": type("Body", (), {"read": lambda self_: body})()}

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start:start + self.page_size]
        more = start + self.page_size < len(keys)
        result = {"Contents": [{"Key": k} for k in page], "IsTruncated": more}
        if more:
            result["NextContinuationToken"] = str(start + self.page_size)
        return result

    def delete_objects(self, Bucket, Delete):
        keys = [o["Key"] for o in Delete["Objects"]]
        self.delete_calls.append(keys)
        assert len(keys) <= DELETE_BATCH
        if self.fail_delete_call:
            raise client_error("InternalError")
        errors = []
        for k in keys:
            if k in self.fail_delete_keys:
                errors.append({"Key": k, "Code": "AccessDenied"})
            else:
                self.objects.pop(k, None)
        return {"Errors": errors} if errors else {}


@pytest.fixture
def s3():
    return FakeS3()


def test_chunks_round_trip(s3):
    cache = JobCache(s3, "b", JOB)
    assert cache.get_chunks() is None
    cache.put_chunks(["a", "b"])
    assert list(s3.objects) == [f"cache/{JOB}/chunks.json"]
    assert cache.get_chunks() == ["a", "b"]


def test_notes_are_reused_only_for_the_same_input_text(s3):
    cache = JobCache(s3, "b", JOB)
    cache.put(1, 2, "text", "notes")
    assert cache.get(1, 2, "text") == "notes"
    assert cache.get(1, 2, "other text") is None       # the batch changed -> do the call again
    assert cache.get(1, 3, "text") is None


def test_a_broken_or_wrong_shaped_cache_file_is_ignored(s3):
    cache = JobCache(s3, "b", JOB)
    s3.objects[f"cache/{JOB}/chunks.json"] = b"{not json"
    assert cache.get_chunks() is None
    s3.objects[f"cache/{JOB}/chunks.json"] = json.dumps({"chunks": [1, 2]}).encode()
    assert cache.get_chunks() is None


def test_read_and_write_errors_never_raise(s3):
    cache = JobCache(s3, "b", JOB)
    s3.fail_get = client_error("AccessDenied")
    assert cache.get_chunks() is None and cache.get(1, 1, "t") is None

    def broken_put(**kwargs):
        raise client_error("AccessDenied")

    s3.put_object = broken_put
    cache.put_chunks(["a"])
    cache.put(1, 1, "t", "n")                           # no exception


def test_cleanup_deletes_only_this_jobs_cache(s3):
    JobCache(s3, "b", JOB).put_chunks(["a"])
    JobCache(s3, "b", JOB).put(1, 1, "t", "n")
    JobCache(s3, "b", OTHER).put_chunks(["x"])
    s3.objects["documents/me/file.pdf"] = b"original"
    assert JobCache(s3, "b", JOB).cleanup() is True
    assert sorted(s3.objects) == [f"cache/{OTHER}/chunks.json", "documents/me/file.pdf"]


def test_cleanup_twice_is_fine(s3):
    cache = JobCache(s3, "b", JOB)
    cache.put_chunks(["a"])
    assert cache.cleanup() and cache.cleanup()
    assert s3.delete_calls == [[f"cache/{JOB}/chunks.json"]]    # the second call found nothing to delete


def test_cleanup_handles_many_objects_with_paging_and_batches():
    s3 = FakeS3(page_size=700)
    for i in range(2500):
        s3.objects[f"cache/{JOB}/map/r1_{i}.json"] = b"x"
    assert JobCache(s3, "b", JOB).cleanup() is True
    assert s3.objects == {}
    assert [len(c) for c in s3.delete_calls] == [1000, 1000, 500]


def test_partial_delete_failure_is_retried_once_and_reported_not_raised(s3, capsys):
    cache = JobCache(s3, "b", JOB)
    cache.put_chunks(["a"])
    cache.put(1, 1, "t", "n")
    stuck = f"cache/{JOB}/chunks.json"
    s3.fail_delete_keys = {stuck}
    assert cache.cleanup() is False                      # no exception
    assert list(s3.objects) == [stuck]                   # the other object was deleted
    assert s3.delete_calls[-1] == [stuck]                # only the failed key was retried
    assert "could not be deleted" in capsys.readouterr().out


def test_a_whole_failed_delete_request_does_not_raise(s3):
    cache = JobCache(s3, "b", JOB)
    cache.put_chunks(["a"])
    s3.fail_delete_call = True
    assert cache.cleanup() is False and len(s3.objects) == 1


def test_a_failed_listing_does_not_raise(s3):
    def broken_list(**kwargs):
        raise client_error("AccessDenied")

    s3.list_objects_v2 = broken_list
    assert JobCache(s3, "b", JOB).cleanup() is False


def test_a_retry_after_a_failed_stage_reuses_the_cache(s3):
    first = JobCache(s3, "b", JOB)
    first.put_chunks(["a", "b"])
    first.put(1, 1, "a", "notes-a")                       # job crashes here; nothing is deleted
    second = JobCache(s3, "b", JOB)                       # next worker, same job
    assert second.get_chunks() == ["a", "b"] and second.get(1, 1, "a") == "notes-a"
