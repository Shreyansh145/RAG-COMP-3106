from rag.llm import call_llm
from rag.prompts import SYSTEM_PROMPT, build_prompt
import re

FALLBACK_ANSWER = "I cannot find that information in the documents."

def generate_answer(query, chunks):
    if not chunks:
        return {"answer": FALLBACK_ANSWER, "sources": []}

    prompt = build_prompt(query, chunks)

    answer = call_llm(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=prompt
    )

    cited_ids = set(re.findall(r"\[([0-9]+)\]", answer))
    valid_ids = {str(i) for i in range(1, len(chunks) + 1)}

    if cited_ids - valid_ids:
        return {"answer": FALLBACK_ANSWER, "sources": []}
        
    if not cited_ids or cited_ids - valid_ids:
        return{"answer": FALLBACK_ANSWER, "sources": []}

    sources = []
    for i, chunk in enumerate(chunks, start=1):
        if str(i) in cited_ids:
            source = {"id": i, "source": chunk["source"]}
            if "page" in chunk:
                source["page"] = chunk["page"]
            sources.append(source)

    return {"answer": answer, "sources": sources}
