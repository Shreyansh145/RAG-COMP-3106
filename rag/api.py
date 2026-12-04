from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag.pipeline import generate_answer
import os
from typing import Annotated
from pydantic import StringConstraints
import httpx
from google.genai.errors import ServerError
app = FastAPI()

NonBlankText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class AskRequest(BaseModel):
    question: NonBlankText
    document_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

def retrieve_chunks(*, query: str, document_id: str):
    if os.getenv("RAG_DEMO_MODE") != "1":
        raise HTTPException(
            status_code=503,
            detail="Documet retrieval is unavailable.",
        )
        
    if document_id != "library-policy":
        raise HTTPException(status_code=404, detail="Document not found.")
    
    return[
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
        )from exc