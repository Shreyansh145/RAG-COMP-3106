"""Document ingestion: text extraction and chunking.

Turns an uploaded PDF, DOCX or TXT file into a list of chunk dicts that the
retriever can index and the answer pipeline can cite:

    {
        "id": "library-policy-3f2a9c1e:fixed:0003",  # stable passage ID
        "doc_id": "library-policy-3f2a9c1e",
        "text": "...",
        "source": "library_policy.pdf",
        "page": 5,              # PDFs only (1-based page the chunk starts on)
        "page_end": 6,          # PDFs, only if the chunk runs onto later pages
        "section": "Fines",     # DOCX only, when the document uses headings
        "chunk_index": 3,
        "strategy": "fixed",    # or "paragraph"
    }

Two chunking strategies are provided so they can be compared (proposal §2.1):
  * "fixed":     overlapping windows of ~250 words with a 50-word overlap.
  * "paragraph": paragraph/section-aware chunks, merging short paragraphs and
                 splitting very long ones, up to ~250 words.

Usage from the command line (indexes into the local ChromaDB store):
    python -m rag.ingestion path/to/file.pdf [more files...] --strategy paragraph
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

DEFAULT_CHUNK_WORDS = 250
DEFAULT_OVERLAP_WORDS = 50

# A PDF whose pages average fewer extractable words than this is treated as
# scanned / image-only rather than silently indexed as near-empty text.
MIN_WORDS_PER_PAGE = 5

# A run of short, unpunctuated paragraphs up to this length is treated as a
# heading and attached to the following chunk.
MAX_HEADING_WORDS = 12

DEFAULT_STRATEGY = "paragraph"


class ExtractionError(Exception):
    """Raised when a document has no usable text (e.g. image-only PDF)."""


@dataclass
class TextUnit:
    """A piece of extracted text plus where it came from."""

    text: str
    page: int | None = None
    section: str | None = None


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------

def extract_units(path: str | Path) -> list[TextUnit]:
    """Extract text from a PDF, DOCX or TXT file as location-tagged units.

    PDFs give one unit per page, DOCX one unit per paragraph (tagged with the
    most recent heading) and TXT one unit for the whole file.
    """
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ExtractionError(
            f"Unsupported file type '{ext}'. Use one of: "
            + ", ".join(sorted(SUPPORTED_EXTENSIONS))
        )
    if not path.is_file():
        raise ExtractionError(f"File not found: {path}")

    if ext == ".pdf":
        units = _extract_pdf(path)
    elif ext == ".docx":
        units = _extract_docx(path)
    else:
        units = _extract_txt(path)

    units = [u for u in units if u.text.strip()]
    if not units:
        raise ExtractionError(
            f"No readable text found in {path.name}. If it is a scanned or "
            "image-only document, it needs OCR before it can be searched."
        )
    return units


def _extract_pdf(path: Path) -> list[TextUnit]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(path)
    except Exception as exc:  # pypdf raises several error types
        raise ExtractionError(f"Could not read PDF {path.name}: {exc}") from exc

    pages = [_clean(page.extract_text() or "") for page in reader.pages]
    pages = _strip_repeated_lines(pages)

    units = []
    for page_number, page_text in enumerate(pages, start=1):
        text = _pdf_paragraphs(page_text)
        if text:
            units.append(TextUnit(text=text, page=page_number))

    total_words = sum(len(u.text.split()) for u in units)
    if reader.pages and total_words < MIN_WORDS_PER_PAGE * len(reader.pages):
        raise ExtractionError(
            f"{path.name} has almost no extractable text "
            f"({total_words} words over {len(reader.pages)} pages). "
            "It is probably scanned or image-only and needs OCR first."
        )
    return units


def _strip_repeated_lines(pages: list[str], edge_lines: int = 3) -> list[str]:
    """Remove running headers/footers (e.g. a title or "Page 3") from PDF pages.

    A line near the top or bottom of a page is dropped when the same line,
    ignoring digits, appears near the edge of at least half the pages (and at
    least 2). Body text is never touched.
    """
    if len(pages) < 2:
        return pages

    def key(line: str) -> str:
        return re.sub(r"\d+", "#", " ".join(line.lower().split()))

    def edge_keys(lines: list[str]) -> set[str]:
        edges = lines[:edge_lines] + lines[-edge_lines:]
        return {key(line) for line in edges if line.strip()}

    page_lines = [page.split("\n") for page in pages]
    counts: dict[str, int] = {}
    for lines in page_lines:
        for k in edge_keys(lines):
            counts[k] = counts.get(k, 0) + 1
    threshold = max(2, (len(pages) + 1) // 2)
    repeated = {k for k, n in counts.items() if n >= threshold}
    if not repeated:
        return pages

    cleaned = []
    for lines in page_lines:
        n = len(lines)
        kept = [
            line
            for i, line in enumerate(lines)
            if not ((i < edge_lines or i >= n - edge_lines) and key(line) in repeated)
        ]
        cleaned.append("\n".join(kept).strip())
    return cleaned


def _pdf_paragraphs(text: str) -> str:
    """Rebuild paragraphs from PDF text, which has a line break on every line.

    A line ends its paragraph when it is noticeably shorter than a typical
    line (the last line of a paragraph, or a heading). Paragraphs are
    returned separated by blank lines, with their lines joined by spaces.
    """
    lines = [line.strip() for line in text.split("\n")]
    lengths = sorted(len(line) for line in lines if line)
    if not lengths:
        return ""
    # "Typical" full-width line: 75th percentile, robust to many short lines
    # (headings, list items, last lines of paragraphs).
    typical = lengths[int(len(lengths) * 0.75)]

    paragraphs, current = [], []
    for line in lines:
        if not line:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        ends_sentence = line[-1] in ".!?:;\"'”)"
        is_short = len(line) < 0.5 * typical
        # A short line right after a finished sentence is a heading: start a
        # new paragraph before it.
        if current and is_short and current[-1][-1] in ".!?":
            paragraphs.append(" ".join(current))
            current = []
        current.append(line)
        if is_short or (ends_sentence and len(line) < 0.85 * typical):
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs)


def _extract_docx(path: Path) -> list[TextUnit]:
    import docx

    try:
        document = docx.Document(str(path))
    except Exception as exc:
        raise ExtractionError(f"Could not read DOCX {path.name}: {exc}") from exc

    from docx.table import Table

    units = []
    current_section = None
    # Walk paragraphs and tables in document order so each table is tagged
    # with the heading it actually sits under. Tables often hold real
    # content in course outlines and policies.
    for block in document.iter_inner_content():
        if isinstance(block, Table):
            rows = []
            for row in block.rows:
                cells = [_clean(cell.text) for cell in row.cells]
                row_text = " | ".join(c for c in dict.fromkeys(cells) if c)
                if row_text:
                    rows.append(row_text)
            if rows:
                units.append(TextUnit(text="\n".join(rows), section=current_section))
            continue

        text = _clean(block.text)
        if not text:
            continue
        style = (block.style.name or "").lower() if block.style else ""
        if style.startswith("heading") or style == "title":
            current_section = text
        units.append(TextUnit(text=text, section=current_section))
    return units


def _extract_txt(path: Path) -> list[TextUnit]:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    return [TextUnit(text=_clean(text))]


def _clean(text: str) -> str:
    """Normalise whitespace while keeping paragraph breaks (blank lines)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)        # re-join hyphenated words
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------

VALID_DOC_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,99}")


def make_doc_id(path: str | Path, content: bytes | None = None) -> str:
    """Stable document ID: filename slug + short hash of the file contents.

    The same file always gets the same ID, so re-ingesting it replaces its
    chunks instead of duplicating them, and passage IDs stay valid.
    """
    path = Path(path)
    if content is None:
        content = path.read_bytes()
    slug = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-") or "doc"
    digest = hashlib.sha1(content).hexdigest()[:8]
    return f"{slug[:40]}-{digest}"


def chunk_fixed(
    units: list[TextUnit],
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[dict]:
    """Overlapping fixed-size word windows across the whole document.

    Each chunk records the page/section of its first word, plus ``page_end``
    when the window runs onto later pages.
    """
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words")

    words: list[str] = []
    origins: list[TextUnit] = []
    for unit in units:
        unit_words = unit.text.split()
        words.extend(unit_words)
        origins.extend([unit] * len(unit_words))

    chunks = []
    step = chunk_words - overlap_words
    start = 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunks.append(_chunk_dict(" ".join(words[start:end]), origins[start], origins[end - 1]))
        if end == len(words):
            break
        start += step
    return chunks


def chunk_paragraphs(
    units: list[TextUnit],
    max_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[dict]:
    """Paragraph/section-aware chunks.

    Paragraphs are packed together until adding the next one would pass
    ``max_words``. A chunk never spans two sections (DOCX headings) or two
    PDF pages, so its page/section citation is exact. A heading left on its
    own (e.g. a document title) is attached to the next chunk instead of
    becoming a chunk by itself. A single paragraph longer than ``max_words``
    is split into overlapping windows.
    """
    paragraphs: list[TextUnit] = []
    for unit in units:
        for para in re.split(r"\n\s*\n", unit.text):
            para = " ".join(para.split())
            if para:
                paragraphs.append(TextUnit(para, unit.page, unit.section))

    chunks: list[dict] = []
    buffer: list[str] = []
    buffer_words = 0
    buffer_origin: TextUnit | None = None

    def flush():
        nonlocal buffer, buffer_words, buffer_origin
        if buffer:
            chunks.append(_chunk_dict("\n\n".join(buffer), buffer_origin))
        buffer, buffer_words, buffer_origin = [], 0, None

    def headings_only() -> bool:
        return buffer_words <= MAX_HEADING_WORDS and not any(p[-1] in ".!?" for p in buffer)

    for para in paragraphs:
        n_words = len(para.text.split())
        boundary = buffer_origin is not None and (
            para.section != buffer_origin.section or para.page != buffer_origin.page
        )

        if buffer and boundary and headings_only():
            # Carry a lone heading forward into the next section/page.
            buffer_origin = para
            boundary = False

        if n_words > max_words:
            prefix = buffer if buffer and headings_only() else []
            if not prefix:
                flush()
            text = " ".join(prefix + [para.text])
            buffer, buffer_words, buffer_origin = [], 0, None
            chunks.extend(chunk_fixed([TextUnit(text, para.page, para.section)], max_words, overlap_words))
            continue

        if buffer and (buffer_words + n_words > max_words or boundary):
            flush()

        if buffer_origin is None:
            buffer_origin = para
        buffer.append(para.text)
        buffer_words += n_words

    flush()
    return chunks


CHUNKERS = {"fixed": chunk_fixed, "paragraph": chunk_paragraphs}


def _chunk_dict(text: str, origin: TextUnit, last: TextUnit | None = None) -> dict:
    chunk = {"text": text}
    if origin.page is not None:
        chunk["page"] = origin.page
        if last is not None and last.page is not None and last.page != origin.page:
            chunk["page_end"] = last.page
    if origin.section:
        chunk["section"] = origin.section
    return chunk


def load_document(
    path: str | Path,
    strategy: str = DEFAULT_STRATEGY,
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    source_name: str | None = None,
    doc_id: str | None = None,
) -> list[dict]:
    """Extract and chunk one file, returning chunk dicts with stable IDs.

    ``source_name`` overrides the displayed file name (useful for Streamlit
    uploads saved to a temp file).
    ``doc_id`` sets the document ID yourself (e.g. ``"library-policy"``)
    instead of the automatic ``<file-slug>-<content-hash>``.
    """
    if strategy not in CHUNKERS:
        raise ValueError(f"Unknown strategy '{strategy}'. Use one of: {list(CHUNKERS)}")

    path = Path(path)
    source = source_name or path.name
    if doc_id is None:
        doc_id = make_doc_id(source, path.read_bytes())
    elif not VALID_DOC_ID.fullmatch(doc_id):
        raise ValueError(
            f"Invalid doc_id '{doc_id}'. Use lowercase letters, digits, '.', '_' or '-'."
        )

    units = extract_units(path)
    raw_chunks = CHUNKERS[strategy](units, chunk_words, overlap_words)

    chunks = []
    for index, chunk in enumerate(raw_chunks):
        chunk.update(
            id=f"{doc_id}:{strategy}:{index:04d}",
            doc_id=doc_id,
            source=source,
            chunk_index=index,
            strategy=strategy,
        )
        chunks.append(chunk)
    return chunks


def ingest_file(path: str | Path, retriever=None, strategy: str = DEFAULT_STRATEGY, **kwargs) -> dict:
    """Extract, chunk, embed and store one file. Returns a short summary."""
    from rag.retriever import Retriever

    retriever = retriever or Retriever()
    chunks = load_document(path, strategy=strategy, **kwargs)
    retriever.add_chunks(chunks)
    return {
        "doc_id": chunks[0]["doc_id"],
        "source": chunks[0]["source"],
        "chunks": len(chunks),
        "strategy": strategy,
    }


def ingest_upload(
    data: bytes,
    filename: str,
    retriever=None,
    strategy: str = DEFAULT_STRATEGY,
    **kwargs,
) -> dict:
    """Ingest an uploaded file given as bytes (e.g. from Streamlit).

        uploaded = st.file_uploader("Upload", type=["pdf", "docx", "txt"])
        if uploaded:
            info = ingest_upload(uploaded.getvalue(), uploaded.name)
            # info["doc_id"] is what /ask expects as document_id

    Raises ``ExtractionError`` for scanned, empty or unsupported files.
    """
    import tempfile

    name = Path(filename).name
    if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ExtractionError(
            f"Unsupported file type '{Path(name).suffix}'. Use one of: "
            + ", ".join(sorted(SUPPORTED_EXTENSIONS))
        )
    # ignore_cleanup_errors: Windows may still hold the temp file briefly.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / ("upload" + Path(name).suffix.lower())
        path.write_bytes(data)
        return ingest_file(path, retriever, strategy=strategy, source_name=name, **kwargs)


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Index documents into ChromaDB.")
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--strategy", choices=list(CHUNKERS), default=DEFAULT_STRATEGY)
    parser.add_argument("--chunk-words", type=int, default=DEFAULT_CHUNK_WORDS)
    parser.add_argument("--overlap-words", type=int, default=DEFAULT_OVERLAP_WORDS)
    parser.add_argument(
        "--doc-id",
        help="Set the document ID yourself (one file only), e.g. --doc-id library-policy",
    )
    args = parser.parse_args(argv)
    if args.doc_id and len(args.files) > 1:
        parser.error("--doc-id can only be used with a single file")

    from rag.retriever import Retriever

    retriever = Retriever()
    for file in args.files:
        try:
            summary = ingest_file(
                file,
                retriever,
                strategy=args.strategy,
                chunk_words=args.chunk_words,
                overlap_words=args.overlap_words,
                doc_id=args.doc_id,
            )
        except ExtractionError as exc:
            print(f"SKIPPED {file}: {exc}")
            continue
        print(
            f"Indexed {summary['source']} as {summary['doc_id']} "
            f"({summary['chunks']} {summary['strategy']} chunks)"
        )


if __name__ == "__main__":
    main()
