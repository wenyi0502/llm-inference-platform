import os
import sys
import time

from inference import generate_response


def main():
    if not os.getenv("GEMINI_API_KEY"):
        print(
            "GEMINI_API_KEY is not configured",
            file=sys.stderr,
        )
        return 1

    prompt = "Reply with exactly: GEMINI_OK"

    print("Starting Gemini live smoke test")

    start = time.perf_counter()

    try:
        result = generate_response(prompt)
    except Exception:
        print(
            "Gemini API request failed",
            file=sys.stderr,
        )
        return 1

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    if not isinstance(result, str):
        print(
            "Invalid response type",
            file=sys.stderr,
        )
        return 1

    if result.strip() != "GEMINI_OK":
        print(
            "Response validation failed",
            file=sys.stderr,
        )
        return 1

    print("Gemini API call succeeded")
    print(f"Latency: {latency_ms:.2f} ms")
    print("Response validated successfully")

    return 0


if __name__ == "__main__":
    sys.exit(main())
