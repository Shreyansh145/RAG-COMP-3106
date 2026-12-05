from rag.pipeline import generate_answer

mock_chunks = [
    {
        "text": "Students can borrow books for 14 days.",
        "source": "library_policy.pdf"
    },
    {
        "text": "Students must pay a $2 fine per day for late returns.",
        "source": "library_policy.pdf"
    }
]

query = "How long can students borrow books?"

result = generate_answer(query, mock_chunks)

print("Answer:", result["answer"])
print("Sources:", result["sources"])
