import os

from google import genai
from google.genai import types

from rag.config import MAX_OUTPUT_TOKENS, MODEL_NAME, TEMPERATURE


class MissingGeminiKey(RuntimeError):
    pass


def call_llm(system_prompt, user_prompt):
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise MissingGeminiKey("Set GEMINI_API_KEY in the backend .env file and restart FastAPI.")
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=TEMPERATURE,
            max_output_tokens=MAX_OUTPUT_TOKENS
        )
    )

    return response.text or ""

