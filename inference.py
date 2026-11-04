
import os

from google import genai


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

