import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()




def call_llm(system_prompt, user_prompt):
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0,
            max_output_tokens=1024
        )
    )

    return response.text or ""

