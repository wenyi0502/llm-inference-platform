
import os

from google import genai

import time
from google.genai import errors


MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-flash-latest",
)


def generate_response(prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured"
        )

    with genai.Client(api_key=api_key) as client:
        result = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
        )

    if not result.text:
        raise RuntimeError(
            "Gemini returned no text"
        )

    return result.text

def call_with_retry(client, model, prompt):
    for attempt in range(3):
        try:
            return client.models.generate_content(
                model=model,
                contents=prompt,
            )
        except errors.ServerError as exc:
            if exc.code != 503 or attempt == 2:
                raise

            time.sleep(2 ** attempt)
