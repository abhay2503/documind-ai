"""Tests for the text-outside-chunks fallback and the empty-extraction check (no models are loaded)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from errors import EMPTY_EXTRACTION, EmptyExtractionError, classify

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def s3_main():
    # Load the real s3_main by path: test_handler replaces the "s3_main" module with a fake in sys.modules.
    import os
    os.environ.setdefault("S3_BUCKET_NAME", "test-bucket")
    spec = importlib.util.spec_from_file_location("s3_main_under_test", ROOT / "s3_main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def item(ref, text, page=1, parent="#/pictures/0"):
    """A text item. By default it sits inside a picture (the case the fallback is for)."""
    return SimpleNamespace(self_ref=ref, text=text, prov=[SimpleNamespace(page_no=page)],
                           parent=SimpleNamespace(cref=parent))


def chunk(*refs):
    return SimpleNamespace(meta=SimpleNamespace(doc_items=[SimpleNamespace(self_ref=r) for r in refs]))


def test_text_already_in_a_chunk_is_not_added_again(s3_main):
    items = [item("#/texts/0", "covered text")]
    assert s3_main.text_outside_chunks(items, [chunk("#/texts/0")]) == []


def test_text_missed_by_the_chunker_is_added_grouped_by_page(s3_main):
    items = [item("#/texts/0", "first", page=2), item("#/texts/1", "second", page=1), item("#/texts/2", "third", page=2)]
    extra = s3_main.text_outside_chunks(items, [])
    assert extra == ["Page 1:\nsecond", "Page 2:\nfirst third"]


def test_long_missed_text_is_split_into_pieces_of_the_chunk_size(s3_main):
    words = " ".join(f"w{i}" for i in range(s3_main.MISSED_CHUNK_WORDS * 2 + 5))
    extra = s3_main.text_outside_chunks([item("#/texts/0", words)], [])
    assert len(extra) == 3
    assert all(len(piece.split()) <= s3_main.MISSED_CHUNK_WORDS + 2 for piece in extra)   # +2 for "Page N:"


def test_body_text_and_headings_are_left_to_the_chunker(s3_main):
    # Headings and body text that the chunker did not list still come out in its chunks: not added again
    items = [item("#/texts/5", "1. Executive Summary", parent="#/body"),
             item("#/texts/6", "normal paragraph", parent="#/body")]
    assert s3_main.text_outside_chunks(items, []) == []


def test_blank_text_is_ignored(s3_main):
    assert s3_main.text_outside_chunks([item("#/texts/0", "   ")], []) == []


def test_an_empty_extraction_is_refused(s3_main):
    with pytest.raises(EmptyExtractionError):
        s3_main.check_not_empty(["", "   "])


def test_an_empty_list_of_chunks_is_refused(s3_main):
    with pytest.raises(EmptyExtractionError):
        s3_main.check_not_empty([])


def test_a_document_with_text_passes_the_check(s3_main):
    s3_main.check_not_empty(["Page 1: some text"])


def test_an_empty_extraction_fails_the_job_with_a_clear_message():
    failure = classify(EmptyExtractionError("no text"))
    assert failure == EMPTY_EXTRACTION
    assert failure.code == "EXTRACTION_EMPTY"
    assert "selectable text" in failure.message
