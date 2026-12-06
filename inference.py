
import os

from google import genai
from google.genai import types


MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3-flash-preview",
)


MAX_OUTPUT_TOKENS = 2048


def generate_response(prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured"
        )

    http_options = types.HttpOptions(
        timeout=30000,
        retry_options=types.HttpRetryOptions(
            attempts=2,
            initial_delay=1,
            max_delay=2,
            http_status_codes=[503],
        ),
    )

    with genai.Client(
        api_key=api_key,
        http_options=http_options,
    ) as client:
        result = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=MAX_OUTPUT_TOKENS,
            ),
        )

    if not result.text:
        raise RuntimeError(
            "Gemini returned no text"
        )

    return result.text
