from unittest.mock import patch
from rag.pipeline import generate_answer

def test_returns_only_the_cited_source():
    chunks = [
        {
            "text": "Students can borrow books for 14 days.",
            "source": "library_policy.pdf"
        },
        {
            "text": "Students must pay a $2 fine per day for late returns",
            "source": "library_policy.pdf"
        },
    ]
    
    with patch("rag.pipeline.call_llm", return_value="The fine is $2 per day [2]."):
        result = generate_answer("What is the late fee?", chunks)
    
    assert result["sources"] == [
        {"id": 2, "source": "library_policy.pdf"},
    ]

def test_empty_chunks_returns_fallback_without_calling_gemini():
    with patch("rag.pipeline.call_llm") as mock_llm:
        result = generate_answer("what is the late fee?", [])
    
    assert result == {
        "answer": "I cannot find that information in the documents.",
        "sources": [],
    }
    mock_llm.assert_not_called
    
def test_unknown_citation_returns_fallback():
    chunks = [{"text": "The late fee is $2 per day.",
               "source": "library_policy.pdf"}]
    with patch("rag.pipeline.call_llm", return_value="The fine is $2 per day [3]."):
        result = generate_answer("What is the late fee?", chunks)
    assert result == {
        "answer": "I cannot find that information in the documents.",
        "sources": []
    }

def test_cited_source_includes_original_pdf_pages():
    chunks = [
        {"text": "Books can be borrowed for 14 days.", "source": "policy.pdf", "page": 2},
        {"text": "Late reutns cost $2 per day.", "source": "policy.pdf", "page": 5},
    ]
    with patch("rag.pipeline.call_llm", return_value="The late fee is $2 per day [2]."):
        result = generate_answer("what iis the late fee?", chunks)
    assert result["sources"] == [
        {"id": 2, "source": "policy.pdf", "page": 5},
    ]
    
def test_uncited_answer_returns_fallback():
    chunks = [
        {"text": "Late returns cost $2 per day.", "source": "policy.pdf", "page": 5}
    ]
    
    with patch("rag.pipeline.call_llm", return_value="The late fee is $2 per day."):
        result = generate_answer("What is the late fee?", chunks)
        
    assert result == {
        "answer" : "I cannot find that information in the documents.",
        "sources": [],
    }    