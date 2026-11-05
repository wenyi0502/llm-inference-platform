
import os
import time

from google import genai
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
        for attempt in range(3):
            try:
                result = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=prompt,
                )

                if not result.text:
                    raise RuntimeError(
                        "Gemini returned no text"
                    )

                return result.text

            except errors.ServerError as exc:
                if exc.code != 503 or attempt == 2:
                    raise

                wait_seconds = 2 ** attempt

                print(
                    "Gemini temporarily unavailable. "
                    f"Retrying in {wait_seconds}s..."
                )
                time.sleep(wait_seconds)
