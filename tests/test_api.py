from unittest.mock import patch

from fastapi.testclient import TestClient

from rag.api import app

import httpx

from google.genai.errors import ServerError

def test_ask_returns_answer_and_cited_page_for_selected_document():
    chunks = [
        {"text": "Late returns cost $2 per day.", "source": "policy.pdf", "page": 5},
    ]
    question = "What is the late fee?"

    with (
        patch("rag.api.retrieve_chunks", return_value=chunks) as retrieve,
        patch("rag.pipeline.call_llm", return_value="The late fee is $2 per day [1]."),
    ):
        with TestClient(app) as client:
            response = client.post(
                "/ask",
                json={"question": question, "document_id": "library-policy"},
            )

    retrieve.assert_called_once_with(query=question, document_id="library-policy")
    assert response.status_code == 200
    assert response.json() == {
        "answer": "The late fee is $2 per day [1].",
        "sources": [{"id": 1, "source": "policy.pdf", "page": 5}],
    }

def test_ask_uses_demo_document_when_demo_mode_is_enabled(monkeypatch):
    monkeypatch.setenv("RAG_DEMO_MODE", "1")
    with patch(
        "rag.pipeline.call_llm",
        return_value="The late fee is $2 per day [1].",
    ):
        with TestClient(app) as client:
            response = client.post(
                "/ask",
                json={
                    "question": "What is the late fee?",
                    "document_id": "library-policy",
                },
            )
    assert response.status_code == 200
    assert response.json() == {
        "answer": "The late fee is $2 per day [1].",
        "sources": [{"id": 1, "source": "policy.pdf", "page": 5}],
    }

def test_blank_question_is_rejected_before_retrieval():
    with patch("rag.api.retrieve_chunks", return_value=[]) as retrieve:
        with TestClient(app) as client:
            response = client.post(
                "/ask",
                json={"question": "   ", "document_id": "library-policy"},
            )

    assert response.status_code == 422
    retrieve.assert_not_called()
    
def test_blank_document_id_is_rejected_before_retrieval():
    with patch("rag.api.retrieve_chunks", return_value=[]) as retrieve:
        with TestClient(app) as client:
            response = client.post(
                "/ask",
                json={"question": "What is the late fee?", "document_id": "   "},
            )

    assert response.status_code == 422
    retrieve.assert_not_called()
    
def test_unknown_document_returns_404(monkeypatch):
    monkeypatch.setenv("RAG_DEMO_MODE", "1")

    with patch("rag.api.generate_answer") as generate:
        with TestClient(app) as client:
            response = client.post(
                "/ask",
                json={"question": "What is the late fee?", "document_id": "missing-doc"},
            )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found."
    generate.assert_not_called()
    
def test_gemini_timeout_returns_504(monkeypatch):
    monkeypatch.setenv("RAG_DEMO_MODE", "1")

    with patch("rag.pipeline.call_llm", side_effect=httpx.ReadTimeout("Timed out")):
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post(
                "/ask",
                json={"question": "What is the late fee?", "document_id": "library-policy"},
            )

    assert response.status_code == 504
    assert response.json()["detail"] == "Answer generation timed out. Please try again."


def test_missing_key_explains_how_to_enable_answers(monkeypatch):
    monkeypatch.setenv("RAG_DEMO_MODE", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "Late fee?", "document_id": "library-policy"})

    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]
    
def test_gemini_is_unavailable_returns_503(monkeypatch):
    monkeypatch.setenv("RAG_DEMO_MODE", "1")
    busy = ServerError(503, {"error": {"message": "Model is busy."}})

    with patch("rag.pipeline.call_llm", side_effect=busy):
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post(
                "/ask",
                json={"question": "What is the late fee?", "document_id": "library-policy"},
            )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Answer generation is temporarily unavailable. Please try again."
    )
