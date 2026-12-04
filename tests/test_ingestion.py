import pytest

from rag.ingestion import (
    ExtractionError,
    TextUnit,
    chunk_fixed,
    chunk_paragraphs,
    extract_units,
    load_document,
    make_doc_id,
)


def words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


# ---- fixed-size chunking -------------------------------------------------

def test_fixed_chunks_have_requested_size_and_overlap():
    chunks = chunk_fixed([TextUnit(words(600))], chunk_words=250, overlap_words=50)

    sizes = [len(c["text"].split()) for c in chunks]
    assert sizes == [250, 250, 200]
    first, second = chunks[0]["text"].split(), chunks[1]["text"].split()
    assert first[-50:] == second[:50]


def test_fixed_chunks_cover_every_word():
    text = words(523)
    chunks = chunk_fixed([TextUnit(text)], chunk_words=100, overlap_words=20)

    covered = set()
    for c in chunks:
        covered.update(c["text"].split())
    assert covered == set(text.split())
    assert chunks[-1]["text"].split()[-1] == "w522"


def test_fixed_chunk_records_page_where_it_starts():
    units = [TextUnit(words(30, "a"), page=1), TextUnit(words(30, "b"), page=2)]
    chunks = chunk_fixed(units, chunk_words=20, overlap_words=0)

    # words 0-19 and 20-39 start on page 1; words 40-59 start on page 2
    assert [c["page"] for c in chunks] == [1, 1, 2]


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        chunk_fixed([TextUnit("a b c")], chunk_words=10, overlap_words=10)


# ---- paragraph-aware chunking --------------------------------------------

def test_paragraph_chunks_pack_short_paragraphs_without_splitting_them():
    text = "\n\n".join(words(40, f"p{i}_") for i in range(5))  # 5 x 40 words
    chunks = chunk_paragraphs([TextUnit(text)], max_words=100)

    assert [len(c["text"].split()) for c in chunks] == [80, 80, 40]
    for c in chunks:
        for para in c["text"].split("\n\n"):
            assert len(para.split()) == 40


def test_paragraph_chunks_split_overlong_paragraphs():
    chunks = chunk_paragraphs([TextUnit(words(300))], max_words=100, overlap_words=10)

    assert all(len(c["text"].split()) <= 100 for c in chunks)
    assert len(chunks) == 4


def test_paragraph_chunks_do_not_cross_sections():
    units = [
        TextUnit("Borrowing rules apply.", section="Borrowing"),
        TextUnit("Fines are $2 per day.", section="Fines"),
    ]
    chunks = chunk_paragraphs(units, max_words=250)

    assert [c["section"] for c in chunks] == ["Borrowing", "Fines"]


def test_paragraph_chunks_do_not_cross_pages():
    units = [
        TextUnit("Students may borrow a book for 14 days.", page=1),
        TextUnit("The late fee is $2 per day.", page=2),
    ]
    chunks = chunk_paragraphs(units, max_words=250)

    assert [(c["page"], c["text"]) for c in chunks] == [
        (1, "Students may borrow a book for 14 days."),
        (2, "The late fee is $2 per day."),
    ]


def test_lone_heading_is_attached_to_next_chunk():
    units = [
        TextUnit("COMP 3106 Course Outline", section="COMP 3106 Course Outline"),
        TextUnit("Grading", section="Grading"),
        TextUnit("The project is worth 40%.", section="Grading"),
    ]
    [chunk] = chunk_paragraphs(units, max_words=250)

    assert chunk["text"] == "COMP 3106 Course Outline\n\nGrading\n\nThe project is worth 40%."
    assert chunk["section"] == "Grading"


def test_fixed_chunk_spanning_pages_records_page_end():
    units = [TextUnit(words(10, "a"), page=1), TextUnit(words(10, "b"), page=2)]
    [chunk] = chunk_fixed(units, chunk_words=50, overlap_words=0)

    assert (chunk["page"], chunk["page_end"]) == (1, 2)


def test_demo_pdf_fee_is_cited_on_its_real_page():
    from pathlib import Path

    pdf = Path(__file__).resolve().parent.parent / "demo_library_policy.pdf"
    if not pdf.exists():
        pytest.skip("demo PDF not present")

    chunks = load_document(pdf, strategy="paragraph")
    fee = next(c for c in chunks if "$2 per day" in c["text"])

    assert fee["page"] == 2
    assert "NORTH CREEK LIBRARY" not in fee["text"]


# ---- extraction and full documents ---------------------------------------

def test_txt_document_gets_stable_ids_and_source(tmp_path):
    path = tmp_path / "Library Policy.txt"
    path.write_text("Books can be borrowed for 14 days.\n\nLate returns cost $2 per day.")

    first = load_document(path, strategy="paragraph")
    second = load_document(path, strategy="paragraph")

    assert [c["id"] for c in first] == [c["id"] for c in second]
    assert first[0]["id"].startswith("library-policy-")
    assert first[0]["id"].endswith(":paragraph:0000")
    assert first[0]["source"] == "Library Policy.txt"


def test_doc_id_changes_when_content_changes():
    assert make_doc_id("a.txt", b"one") != make_doc_id("a.txt", b"two")
    assert make_doc_id("a.txt", b"one") == make_doc_id("a.txt", b"one")


def test_docx_extraction_tracks_headings(tmp_path):
    import docx

    document = docx.Document()
    document.add_heading("Fines", level=1)
    document.add_paragraph("Late returns cost $2 per day.")
    path = tmp_path / "policy.docx"
    document.save(path)

    units = extract_units(path)

    assert units[-1].text == "Late returns cost $2 per day."
    assert units[-1].section == "Fines"


def test_docx_tables_are_kept_under_their_heading(tmp_path):
    import docx

    document = docx.Document()
    document.add_heading("Grading", level=1)
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Final project"
    table.cell(0, 1).text = "40%"
    document.add_heading("Late Policy", level=1)
    document.add_paragraph("Late work loses 10% per day.")
    path = tmp_path / "outline.docx"
    document.save(path)

    units = extract_units(path)
    table_unit = next(u for u in units if "Final project" in u.text)

    assert table_unit.text == "Final project | 40%"
    assert table_unit.section == "Grading"


def test_running_headers_and_page_numbers_are_removed():
    from rag.ingestion import _strip_repeated_lines

    bodies = ["Books can be borrowed.", "Late fees are $2 per day.", "Rooms can be booked."]
    pages = [f"LIBRARY GUIDE\n{body}\nPage {i}" for i, body in enumerate(bodies, start=1)]

    assert _strip_repeated_lines(pages) == bodies


def test_single_page_pdf_text_is_left_alone():
    from rag.ingestion import _strip_repeated_lines

    assert _strip_repeated_lines(["Title\nBody\nPage 1"]) == ["Title\nBody\nPage 1"]


def test_pdf_extraction_returns_page_numbers():
    from pathlib import Path

    pdf = Path(__file__).resolve().parent.parent / "demo_library_policy.pdf"
    if not pdf.exists():
        pytest.skip("demo PDF not present")

    chunks = load_document(pdf)

    assert chunks
    assert all(isinstance(c["page"], int) and c["page"] >= 1 for c in chunks)


def test_pdf_line_breaks_are_rebuilt_into_paragraphs():
    from rag.ingestion import _pdf_paragraphs

    raw = (
        "Borrowing books\n"
        "Students may borrow a circulating book for fourteen days and can\n"
        "renew it once online.\n"
        "Late returns are charged two dollars per day for every item that\n"
        "is overdue.\n"
    )

    assert _pdf_paragraphs(raw).split("\n\n") == [
        "Borrowing books",
        "Students may borrow a circulating book for fourteen days and can renew it once online.",
        "Late returns are charged two dollars per day for every item that is overdue.",
    ]


def test_pdf_heading_after_full_width_sentence_starts_new_paragraph():
    from rag.ingestion import _pdf_paragraphs

    raw = (
        "Students may borrow a circulating book for fourteen days.\n"
        "Renewals\n"
        "A book may be renewed once if nobody placed a hold.\n"
    )

    assert _pdf_paragraphs(raw).split("\n\n") == [
        "Students may borrow a circulating book for fourteen days.",
        "Renewals",
        "A book may be renewed once if nobody placed a hold.",
    ]


def test_image_only_pdf_is_reported_not_indexed(tmp_path):
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    path = tmp_path / "scan.pdf"
    with open(path, "wb") as f:
        writer.write(f)

    with pytest.raises(ExtractionError, match="OCR"):
        load_document(path)


def test_empty_and_unsupported_files_raise(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n\n ")
    with pytest.raises(ExtractionError):
        load_document(empty)

    other = tmp_path / "slides.pptx"
    other.write_bytes(b"x")
    with pytest.raises(ExtractionError, match="Unsupported"):
        load_document(other)


# ---- custom document IDs and uploads --------------------------------------

def test_custom_doc_id_is_used_for_every_chunk(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text("Late returns cost $2 per day.")

    chunks = load_document(path, doc_id="library-policy")

    assert chunks[0]["doc_id"] == "library-policy"
    assert chunks[0]["id"] == "library-policy:paragraph:0000"


def test_invalid_custom_doc_id_is_rejected(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text("Late returns cost $2 per day.")

    with pytest.raises(ValueError, match="Invalid doc_id"):
        load_document(path, doc_id="Library Policy!")
