import os
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "gemini-3.1-flash-lite"
)

TEMPERATURE = 0
MAX_OUTPUT_TOKENS = 1024
