import os
import sys

from google import genai


def main():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        print(
            "GEMINI_API_KEY is not configured",
            file=sys.stderr,
        )
        return 1

    try:
        with genai.Client(api_key=api_key) as client:
            for model in client.models.list():
                actions = model.supported_actions or []

                if "generateContent" in actions:
                    print(model.name)

    except Exception:
        print(
            "Gemini model discovery failed",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
