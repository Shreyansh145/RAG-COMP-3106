# AskMyDocs

Abstention-aware retrieval-augmented question answering over user documents (COMP 3106, Group 69).

## Setup

```bash
pip install -r requirements.txt
```

The first run downloads the `all-MiniLM-L6-v2` embedding model (~90 MB) from Hugging Face.

## Document processing and retrieval (`rag/ingestion.py`, `rag/retriever.py`)

Index documents (PDF, DOCX, TXT) into the local ChromaDB store in `.chroma/`:

```bash
python -m rag.ingestion docs/policy.pdf docs/outline.docx --strategy paragraph
```

Use it from code:

```python
from rag.ingestion import load_document, ExtractionError
from rag.retriever import Retriever, DocumentNotFound

retriever = Retriever()                        # Retriever(persist_dir=None) = in-memory
chunks = load_document("policy.pdf", strategy="fixed")   # or "paragraph"
retriever.add_chunks(chunks)

hits = retriever.search("What is the late fee?", k=3,
                        doc_id=chunks[0]["doc_id"],      # optional: one document
                        strategy="fixed",                # optional: one chunking strategy
                        method="hybrid")                 # "dense" | "bm25" | "hybrid"
```

Each hit is a dict with `id`, `doc_id`, `text`, `source`, `page` (PDFs), `section` (DOCX headings),
`chunk_index`, `strategy`, `score` and `rank`. Hits can be passed straight to
`rag.pipeline.generate_answer(question, hits)`. Hybrid hits also include `dense_score`, `bm25_score`,
`dense_rank` and `bm25_rank` for the abstention step.

- **Chunking:** `paragraph` (default) = paragraphs packed up to 250 words, never crossing a PDF page
  or DOCX heading, so each chunk's citation is exact; lone headings join the next chunk; overlong
  paragraphs are split with overlap. `fixed` = 250-word windows with a 50-word overlap; chunks that
  run across pages carry `page_end`.
- **PDF clean-up:** running headers/footers and page numbers are removed, and paragraphs are rebuilt
  from PDF line breaks.
- **Passage IDs** are stable (`<file-slug>-<content-hash>:<strategy>:<index>`), so citations survive
  re-indexing; re-adding a file replaces its chunks instead of duplicating them.
- **Extraction failures** (scanned/image-only PDFs, empty or unsupported files) raise
  `ExtractionError` instead of being silently indexed.
- **Document IDs** are automatic, or set your own with `--doc-id` / `load_document(..., doc_id=...)`.
  To make the demo PDF answer to the `library-policy` ID used by `rag/api.py`:
  `python -m rag.ingestion demo_library_policy.pdf --doc-id library-policy`
- **Streamlit uploads:** `ingest_upload(uploaded.getvalue(), uploaded.name)` indexes a file from
  `st.file_uploader` and returns its `doc_id`, `source` and chunk count.
- `retriever.list_documents()` lists indexed documents (for the Streamlit document picker), and
  `rag.retriever.retrieve_chunks(query=..., document_id=...)` matches the signature used in
  `rag/api.py`; it raises `DocumentNotFound` for unknown IDs (map this to HTTP 404).

## Tests

```bash
python -m pytest
```

The retriever tests use a small offline stand-in embedder, so they don't download the model.
To check the whole pipeline with the real model (and get indexing/latency numbers):

```bash
python scripts/check_retrieval.py
```
