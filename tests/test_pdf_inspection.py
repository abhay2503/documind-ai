"""Tests for pdf_inspection: the page rules (pure) and the Poppler checks (real files)."""

from pathlib import Path

import pytest
from PIL import Image

import pdf_inspection
from pdf_inspection import MIN_WORDS, Page, classify_page, inspect_pdf, route_for

SAMPLES = Path(__file__).resolve().parent.parent / "samples"

PROSE = "This is a normal sentence with plenty of real words in it. " * 6   # well above MIN_WORDS
TABLE_ROW = "  Category                   How it works                         Best for"


def words(n):
    return " ".join(["word"] * n)


# ---------------------------------------------------------------
# Page rules (no Poppler needed)
# ---------------------------------------------------------------
def test_a_page_with_enough_text_and_no_images_is_text():
    assert classify_page(1, PROSE, images=0).kind == "text"


def test_the_word_threshold_is_exactly_min_words():
    assert classify_page(1, words(MIN_WORDS), images=0).kind == "text"
    assert classify_page(1, words(MIN_WORDS - 1), images=0).kind == "sparse"


def test_a_page_with_almost_no_text_and_no_images_is_sparse():
    assert classify_page(5, "1", images=0).kind == "sparse"      # a page number only


def test_a_page_with_little_text_and_an_image_is_scanned():
    assert classify_page(2, "", images=1).kind == "scanned"


def test_a_page_with_text_and_an_image_is_uncertain_so_it_goes_to_docling():
    assert classify_page(3, PROSE, images=2).kind == "uncertain"


def test_a_page_with_three_table_rows_is_complex():
    text = "\n".join([TABLE_ROW] * 3 + [PROSE])
    assert classify_page(4, text, images=0).kind == "complex"


def test_two_table_rows_are_not_enough():
    text = "\n".join([TABLE_ROW] * 2 + [PROSE])
    assert classify_page(4, text, images=0).kind == "text"


def test_numbers_and_symbols_are_not_counted_as_words():
    assert classify_page(1, "1 2 3 4 5 - - - ! ? " * 20, images=0).kind == "sparse"


# ---------------------------------------------------------------
# Document route
# ---------------------------------------------------------------
def page(kind):
    return Page(number=1, words=0, images=0, table_lines=0, kind=kind)


def test_all_text_pages_give_the_text_route():
    assert route_for([page("text"), page("sparse")]).route == "text"


@pytest.mark.parametrize("kind", ["complex", "scanned", "uncertain"])
def test_one_page_that_needs_docling_sends_the_whole_document_to_docling(kind):
    result = route_for([page("text"), page(kind)])
    assert result.route == "docling"
    assert f"{kind}" in result.reason


# ---------------------------------------------------------------
# Real files (Poppler)
# ---------------------------------------------------------------
def test_the_sample_pdf_gets_the_text_route_and_its_blank_page_is_sparse():
    result = inspect_pdf(str(SAMPLES / "small.pdf"))
    assert result.route == "text", result.reason
    assert len(result.pages) == 5
    assert result.pages[4].kind == "sparse"                       # page 5 has 5 words


def test_an_image_only_pdf_is_scanned_and_goes_to_docling(tmp_path):
    scan = tmp_path / "scan.pdf"
    Image.new("RGB", (400, 400), "white").save(scan, "PDF")      # a page with no text layer
    result = inspect_pdf(str(scan))
    assert result.route == "docling"
    assert result.pages[0].kind == "scanned"


def test_a_file_that_is_not_a_pdf_goes_to_docling_with_a_reason(tmp_path):
    fake = tmp_path / "not-a-pdf.pdf"
    fake.write_text("hello")
    result = inspect_pdf(str(fake))
    assert result.route == "docling"
    assert "could not inspect" in result.reason or "page count" in result.reason


def test_missing_poppler_goes_to_docling_with_a_reason(monkeypatch):
    monkeypatch.setattr(pdf_inspection.shutil, "which", lambda tool: None)
    result = inspect_pdf(str(SAMPLES / "small.pdf"))
    assert result.route == "docling"
    assert "poppler tool missing" in result.reason
