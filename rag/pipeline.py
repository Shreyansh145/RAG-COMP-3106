from rag.llm import call_llm
from rag.prompts import SYSTEM_PROMPT, build_prompt


def generate_answer(query, chunks):
    if not chunks:
        return {
            "answer": "I cannot find that information in the documents.",
            "sources": []
        }

    prompt = build_prompt(query, chunks)

    answer = call_llm(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=prompt
    )

    return {
        "answer": answer,
        "sources": [
            {"id": i, "source": chunk["source"]}
            for i, chunk in enumerate(chunks, start=1)
        ]
    }
