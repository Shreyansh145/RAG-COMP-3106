import hashlib
import math
import uuid

import pytest

from rag.ingestion import load_document
from rag.retriever import DocumentNotFound, Retriever, tokenize


class HashingEmbedder:
    """Offline stand-in for all-MiniLM: bag-of-words hashed into 256 dims."""

    dims = 256

    def _embed(self, text):
        vec = [0.0] * self.dims
        for token in tokenize(text):
            vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dims] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


@pytest.fixture
def retriever():
    # Unique collection per test so in-memory Chroma state never leaks.
    return Retriever(persist_dir=None, collection_name=f"t-{uuid.uuid4().hex}", embedder=HashingEmbedder())


@pytest.fixture
def policy(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text(
        "Students can borrow books for 14 days.\n\n"
        "Late returns cost a fine of $2 per day.\n\n"
        "The library opens at 8 am on weekdays.\n\n"
        "Laptops can be borrowed for 4 hours from the front desk."
    )
    return path


def ids(hits):
    return [h["id"] for h in hits]


@pytest.mark.parametrize("method", ["dense", "bm25", "hybrid"])
def test_each_method_finds_the_relevant_passage(retriever, policy, method):
    retriever.add_chunks(load_document(policy, strategy="paragraph", chunk_words=12))

    hits = retriever.search("late return fine", k=2, method=method)

    assert "fine of $2" in hits[0]["text"]
    assert [h["rank"] for h in hits] == [1, 2]
    assert hits[0]["score"] >= hits[1]["score"]


def test_hits_can_be_passed_to_answer_pipeline(retriever, policy):
    from unittest.mock import patch

    from rag.pipeline import generate_answer

    retriever.add_chunks(load_document(policy, strategy="paragraph", chunk_words=12))
    hits = retriever.search("late fine", k=1)

    with patch("rag.pipeline.call_llm", return_value="It is $2 per day [1]."):
        result = generate_answer("What is the late fine?", hits)

    assert result["sources"] == [{"id": 1, "source": "policy.txt"}]


def test_search_can_be_restricted_to_one_document(retriever, policy, tmp_path):
    other = tmp_path / "other.txt"
    other.write_text("Late fines for parking are $50.")
    policy_chunks = load_document(policy, strategy="paragraph", chunk_words=12)
    retriever.add_chunks(policy_chunks)
    retriever.add_chunks(load_document(other))

    hits = retriever.search("late fines", k=10, doc_id=policy_chunks[0]["doc_id"])

    assert hits and all(h["source"] == "policy.txt" for h in hits)


def test_unknown_document_raises(retriever, policy):
    retriever.add_chunks(load_document(policy))

    with pytest.raises(DocumentNotFound):
        retriever.search("fine", doc_id="missing-doc")


def test_reingesting_replaces_instead_of_duplicating(retriever, policy):
    chunks = load_document(policy, strategy="paragraph", chunk_words=12)
    retriever.add_chunks(chunks)
    retriever.add_chunks(chunks)

    assert len(retriever.get_chunks()) == len(chunks)
    [doc] = retriever.list_documents()
    assert doc["chunks"] == len(chunks)
    assert doc["source"] == "policy.txt"


def test_strategies_are_stored_separately(retriever, policy):
    retriever.add_chunks(load_document(policy, strategy="fixed"))
    retriever.add_chunks(load_document(policy, strategy="paragraph", chunk_words=12))

    [doc] = retriever.list_documents()
    assert doc["strategies"] == ["fixed", "paragraph"]
    hits = retriever.search("fine", k=10, strategy="paragraph")
    assert all(h["strategy"] == "paragraph" for h in hits)


def test_page_metadata_survives_storage(retriever):
    chunks = [
        {"id": "d:fixed:0000", "doc_id": "d", "text": "Late returns cost $2 per day.",
         "source": "policy.pdf", "page": 5, "chunk_index": 0, "strategy": "fixed"},
    ]
    retriever.add_chunks(chunks)

    [hit] = retriever.search("late returns", k=1)

    assert hit["page"] == 5
    assert "section" not in hit


def test_hybrid_exposes_component_scores(retriever, policy):
    retriever.add_chunks(load_document(policy, strategy="paragraph", chunk_words=12))

    top = retriever.search("late fine", k=1, method="hybrid")[0]

    assert {"dense_score", "bm25_score", "dense_rank", "bm25_rank"} <= top.keys()


def test_delete_document_and_empty_search(retriever, policy):
    chunks = load_document(policy)
    retriever.add_chunks(chunks)
    retriever.delete_document(chunks[0]["doc_id"])

    assert retriever.list_documents() == []
    for method in ("dense", "bm25", "hybrid"):
        assert retriever.search("fine", method=method) == []


def test_blank_query_returns_nothing(retriever, policy):
    retriever.add_chunks(load_document(policy))
    assert retriever.search("   ") == []


# ---- uploads and the team's /ask endpoint ---------------------------------

def test_upload_bytes_are_indexed_under_the_original_file_name(retriever):
    from rag.ingestion import ingest_upload

    info = ingest_upload(b"Late returns cost $2 per day.", "My Policy.txt", retriever)

    assert info["source"] == "My Policy.txt"
    assert info["doc_id"].startswith("my-policy-")
    [hit] = retriever.search("late returns", k=1, doc_id=info["doc_id"])
    assert hit["source"] == "My Policy.txt"


def test_upload_of_unsupported_type_is_rejected(retriever):
    from rag.ingestion import ExtractionError, ingest_upload

    with pytest.raises(ExtractionError, match="Unsupported"):
        ingest_upload(b"x", "slides.pptx", retriever)


def test_demo_pdf_indexed_as_library_policy_works_through_ask_endpoint(retriever, monkeypatch):
    """Exercise document discovery and /ask through the real API wiring."""
    from pathlib import Path
    from unittest.mock import patch

    from fastapi.testclient import TestClient

    import rag.retriever as retriever_module
    from rag.api import app

    pdf = Path(__file__).resolve().parent.parent / "demo_library_policy.pdf"
    retriever.add_chunks(load_document(pdf, doc_id="library-policy"))
    monkeypatch.setattr(retriever_module, "_default_retriever", retriever)
    monkeypatch.delenv("RAG_DEMO_MODE", raising=False)

    with patch("rag.pipeline.call_llm", return_value="The late fee is $2 per day [1]."):
        with TestClient(app) as client:
            listed = client.get("/documents")
            assert listed.status_code == 200
            assert [doc["doc_id"] for doc in listed.json()] == ["library-policy"]
            upload = client.post("/documents", files={"file": ("My handbook.pdf", pdf.read_bytes(), "application/pdf")})
            assert upload.status_code == 200
            uploaded_id = upload.json()["doc_id"]
            assert uploaded_id != "library-policy"
            assert uploaded_id in [doc["doc_id"] for doc in client.get("/documents").json()]
            answer = client.post("/ask", json={"question": "What is the late fee per day?", "document_id": uploaded_id})
            assert answer.json()["sources"] == [{"id": 1, "source": "My handbook.pdf", "page": 2}]
            missing = client.post("/ask", json={"question": "Late fee?", "document_id": "other"})
            assert missing.status_code == 404
            response = client.post(
                "/ask",
                json={"question": "What is the late fee per day?", "document_id": "library-policy"},
            )

    assert response.status_code == 200
    assert response.json()["sources"][0] == {
        "id": 1, "source": "demo_library_policy.pdf", "page": 2,
    }
