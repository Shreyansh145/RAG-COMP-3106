# AskMyDocs

Abstention-aware retrieval-augmented question answering over user documents (COMP 3106, Group 69).

## Run AskMyDocs on Windows

From the repository root in PowerShell, create a local environment and install the UI and backend dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Set `GEMINI_API_KEY` in the project's local `.env` file. The backend sends the question and retrieved passages to Gemini to generate the cited answer. You can set `MODEL_NAME` to choose a Gemini model available to your key. Leave `RAG_DEMO_MODE` unset or set it to `0` to use indexed documents.

In the first terminal, index the bundled PDF and start the API. The first indexing run downloads the `all-MiniLM-L6-v2` embedding model from Hugging Face. Later runs reuse the model and the local `.chroma/` index.

```powershell
.\.venv\Scripts\python -m rag.ingestion demo_library_policy.pdf --doc-id library-policy
.\.venv\Scripts\python -m uvicorn rag.api:app --port 8000
```

In a second terminal at the repository root, start the UI.

```powershell
.\.venv\Scripts\python -m streamlit run rag/app.py
```

Open [AskMyDocs](http://localhost:8501), select `demo_library_policy.pdf`, and ask “What is the late fee for an overdue book?” The policy gives **$2 per day on page 2**. Expand the source citations to check the answer. The [local API docs](http://127.0.0.1:8000/docs) also let you try `GET /documents` and `POST /ask`.

To use your own PDF, open **Documents** in the sidebar, choose a file under **Upload a PDF**, and click **Add PDF**. The app indexes the file and selects it for questions. For DOCX or TXT, use the ingestion command with the file path and omit `--doc-id library-policy`. To run the example with sample passages, use `python -m rag.main` from the repository root.

Use **New chat** in the sidebar to start another conversation. **Chat history** restores the selected document, messages, and citations. Open the same app address in another tab to work in two chats at once. Transcripts are stored locally in `.chat_history/`. A random identifier in browser storage connects your browser profile to its chats.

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

## Evaluation on QASPER (`evaluation/`)

Reproduces the experiments in the report on fixed-seed samples of QASPER v0.3
(100 test, 100 dev and 150 train papers, seed 3106):

```powershell
.\.venv\Scripts\python -m evaluation.run_eval --download                    # retrieval + abstention (~15 min)
.\.venv\Scripts\python -m evaluation.run_eval --generate 100 --baselines     # + Gemini answers (needs GEMINI_API_KEY)
```

- **Retrieval:** Recall@1/3/5 and MRR@10 of gold evidence for BM25, dense and hybrid search with
  fixed and paragraph chunking. A chunk counts as relevant when it covers at least half of a gold
  evidence paragraph; figure/table evidence and evidence not found in the text are logged and excluded.
  The configuration used downstream is selected on dev by Recall@3.
- **Abstention:** a threshold on the top dense similarity and a logistic-regression classifier
  (top score, top-1/top-2 gap, mean of top 3, top BM25 score) fit on train. Thresholds are tuned on
  dev only; precision/recall/F1 for unanswerable questions, AUROC, false abstentions, unsupported
  answers and risk-coverage curves are reported on test.
- **Answers (optional):** token F1 against the QASPER references, prompt-only vs combined abstention,
  and with `--baselines` a no-retrieval and a 1-passage baseline. Gemini calls are cached in
  `results/generation_cache.jsonl`, so an interrupted run resumes where it stopped.

Results are written to `results/` (`summary.md`, `metrics.json`, per-question CSVs,
`risk_coverage.png`, `examples.md`, and `faithfulness_sheet.csv` for the two-person
faithfulness check).
