"""End-to-end check of ingestion + embeddings + ChromaDB + search with the real model.

Run from the repository root:
    python scripts/check_retrieval.py

It indexes demo_library_policy.pdf into a temporary ChromaDB store, asks
questions whose answer page is known, and reports whether each search method
puts the right page first. It also prints model-load, indexing and query
times (useful for the report's efficiency section).
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

# Hide Hugging Face's harmless Windows symlink-cache warning.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.ingestion import load_document  # noqa: E402
from rag.retriever import SEARCH_METHODS, Retriever, SentenceTransformerEmbedder  # noqa: E402

PDF = ROOT / "demo_library_policy.pdf"

# (question, page that holds the answer)
QUESTIONS = [
    ("How long can I borrow a book?", 1),
    ("Can a book be renewed?", 1),
    ("What is the late fee for an overdue book?", 2),
    ("What is the most I can be charged for one overdue book?", 2),
    ("How far ahead can I reserve a study room?", 3),
    ("How long does a study room booking last?", 3),
]
UNANSWERABLE = [
    "Can I bring food into the library?",
    "What is the Wi-Fi password?",
]


def main(embedder=None) -> int:
    embedder = embedder or SentenceTransformerEmbedder()

    t0 = time.perf_counter()
    embedder.embed_query("warm up")  # loads (and on first run downloads) the model
    load_s = time.perf_counter() - t0
    print(f"Model: {getattr(embedder, 'model_name', type(embedder).__name__)}")
    print(f"Model load: {load_s:.1f}s")
    dims = len(embedder.embed_query("test"))
    print(f"Embedding size: {dims}")

    # ignore_cleanup_errors: on Windows ChromaDB keeps its files open until the
    # process exits, so the temporary folder can't always be deleted here.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as store:
        retriever = Retriever(persist_dir=store, embedder=embedder)

        t0 = time.perf_counter()
        chunks = load_document(PDF, strategy="paragraph")
        retriever.add_chunks(chunks)
        index_s = time.perf_counter() - t0
        print(f"Indexed {PDF.name}: {len(chunks)} chunks in {index_s:.2f}s\n")

        failures = 0
        latencies = []
        print(f"{'question':58} " + " ".join(f"{m:>8}" for m in SEARCH_METHODS))
        for question, page in QUESTIONS:
            row = []
            for method in SEARCH_METHODS:
                t0 = time.perf_counter()
                top = retriever.search(question, k=1, method=method)[0]
                latencies.append(time.perf_counter() - t0)
                ok = top.get("page") == page
                failures += not ok
                row.append(("ok" if ok else f"p.{top.get('page')}") + f" {top['score']:.2f}"[:6])
            print(f"{question[:58]:58} " + " ".join(f"{cell:>8}" for cell in row))

        print("\nTop dense score for questions the document cannot answer")
        print("(should be noticeably lower than for the answerable ones above):")
        for question in UNANSWERABLE:
            top = retriever.search(question, k=1, method="dense")[0]
            print(f"  {top['score']:.2f}  {question}")

        latencies.sort()
        print(f"\nMedian search latency: {latencies[len(latencies) // 2] * 1000:.0f} ms")

    total = len(QUESTIONS) * len(SEARCH_METHODS)
    print(f"\nRESULT: {total - failures}/{total} searches put the right page first.")
    print("PASS" if failures == 0 else "CHECK the rows marked with a page number above.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
