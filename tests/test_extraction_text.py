"""Tests for the digital text path (Poppler) and its switch. Uses the sample PDF; no models are loaded."""

import importlib.util
import os
from pathlib import Path

import pytest

import extraction_text as et
from cache import JobCache

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "samples" / "small.pdf"


def test_repeated_headers_and_footers_are_removed():
    pages = [f"Company Report\nbody text {n}\nPage {n} of 4" for n in range(1, 5)]
    cleaned = et.drop_repeated_edges(pages)
    assert all("Company Report" not in page for page in cleaned)
    assert all(f"body text {n}" in cleaned[n - 1] for n in range(1, 5))


def test_a_line_that_is_not_repeated_is_kept():
    pages = ["Unique title\nbody a", "Other title\nbody b", "Third\nbody c"]
    cleaned = et.drop_repeated_edges(pages)
    assert "Unique title" in cleaned[0] and "Other title" in cleaned[1]


def test_bare_page_numbers_are_removed_anywhere():
    cleaned = et.drop_repeated_edges(["text one\n\n7\n\ntext two"])
    assert "7" not in cleaned[0].split() and "text one" in cleaned[0] and "text two" in cleaned[0]


def test_chunks_start_with_their_page_and_never_cross_pages():
    chunks = et.chunk_pages(["alpha beta", "gamma delta"])
    assert chunks == ["Page 1:\nalpha beta", "Page 2:\ngamma delta"]


def test_paragraphs_are_grouped_up_to_the_chunk_size():
    para = " ".join(["w"] * (et.CHUNK_WORDS // 2))
    chunks = et.chunk_pages([f"{para}\n\n{para}\n\n{para}"])
    assert len(chunks) == 2
    assert all(len(c.split()) <= et.CHUNK_WORDS + 2 for c in chunks)   # +2 for "Page N:"


def test_a_very_long_paragraph_is_cut_into_pieces():
    long_text = " ".join(f"w{i}" for i in range(et.CHUNK_WORDS * 3 + 1))
    chunks = et.chunk_pages([long_text])
    assert len(chunks) == 4


def test_the_sample_pdf_gives_text_chunks_with_its_words():
    chunks = et.extract_text_chunks(str(SAMPLE))
    assert chunks and all(c.startswith("Page ") for c in chunks)
    joined = " ".join(chunks)
    assert "Executive" in joined or "Summary" in joined or len(joined.split()) > 1000


def test_cache_reuses_chunks_only_with_the_same_version():
    class FakeS3:
        def __init__(self):
            self.objects = {}

        def get_object(self, Bucket, Key):
            import io
            import json
            if Key not in self.objects:
                raise __import__("botocore.exceptions", fromlist=["ClientError"]).ClientError(
                    {"Error": {"Code": "NoSuchKey"}}, "GetObject")
            return {"Body": io.BytesIO(self.objects[Key])}

        def put_object(self, Bucket, Key, Body, ContentType):
            self.objects[Key] = Body

    s3 = FakeS3()
    cache = JobCache(s3, "bucket", "job_" + "a" * 32)
    cache.put_chunks(["x"], "router-on")
    assert cache.get_chunks("router-on") == ["x"]
    assert cache.get_chunks("router-off") is None
    assert cache.get_chunks() == ["x"]            # no version asked: old behaviour


@pytest.mark.parametrize("value,expected", [("on", True), ("ON", True), ("off", False), ("", False)])
def test_the_flag_is_on_only_when_set_to_on(monkeypatch, value, expected):
    os.environ.setdefault("S3_BUCKET_NAME", "test-bucket")
    spec = importlib.util.spec_from_file_location("s3_main_flag_test", ROOT / "s3_main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("EXTRACTION_ROUTER", value)
    assert module.text_route_on() is expected


def test_the_flag_is_off_when_missing(monkeypatch):
    os.environ.setdefault("S3_BUCKET_NAME", "test-bucket")
    spec = importlib.util.spec_from_file_location("s3_main_flag_test2", ROOT / "s3_main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv("EXTRACTION_ROUTER", raising=False)
    assert module.text_route_on() is False
