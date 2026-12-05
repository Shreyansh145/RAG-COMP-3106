import os
from typing import Annotated

import httpx
from fastapi import FastAPI, HTTPException, UploadFile
from google.genai.errors import ServerError
from pydantic import BaseModel, StringConstraints

from rag.ingestion import ExtractionError, ingest_upload
from rag.llm import MissingGeminiKey
from rag.pipeline import generate_answer
from rag.retriever import DocumentNotFound, get_retriever, retrieve_chunks as search_index

app = FastAPI()

NonBlankText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class AskRequest(BaseModel):
    question: NonBlankText
    document_id: NonBlankText


@app.get("/documents")
def list_documents():
    if os.getenv("RAG_DEMO_MODE") == "1":
        return [{"doc_id": "library-policy", "source": "Library Policy (Demo)"}]
    return get_retriever().list_documents()


@app.post("/documents")
def upload_document(file: UploadFile):
    if os.getenv("RAG_DEMO_MODE") == "1":
        raise HTTPException(409, "To upload a PDF, turn off RAG_DEMO_MODE and restart FastAPI.")
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(415, "Choose a PDF file.")
    try:
        return ingest_upload(file.file.read(), file.filename, get_retriever())
    except ExtractionError as exc:
        raise HTTPException(422, str(exc)) from exc


def retrieve_chunks(*, query: str, document_id: str):
    if os.getenv("RAG_DEMO_MODE") != "1":
        try:
            return search_index(query=query, document_id=document_id)
        except DocumentNotFound as exc:
            raise HTTPException(status_code=404, detail="Document not found.") from exc

    if document_id != "library-policy":
        raise HTTPException(status_code=404, detail="Document not found.")

    return [
        {
            "text": "Students must pay a $2 fine per day for late returns.",
            "source": "policy.pdf",
            "page": 5,
        }
    ]


@app.post("/ask")
def ask(request: AskRequest):
    chunks = retrieve_chunks(
        query=request.question,
        document_id=request.document_id,
    )
    try:
        return generate_answer(request.question, chunks)
    except MissingGeminiKey as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="Answer generation timed out. Please try again.",
        ) from exc
    except ServerError as exc:
        if exc.code != 503:
            raise
        raise HTTPException(
            status_code=503,
            detail="Answer generation is temporarily unavailable. Please try again.",
        ) from exc
