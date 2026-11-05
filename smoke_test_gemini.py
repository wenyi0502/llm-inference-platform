
import os
import time

from inference import generate_response


def main():
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY is missing"
        )

    prompt = "Reply with exactly: GEMINI_OK"

    print("Starting Gemini live smoke test")

    start = time.perf_counter()

    result = generate_response(prompt)

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    if not isinstance(result, str):
        raise RuntimeError(
            "Gemini response is not text"
        )

    if not result.strip():
        raise RuntimeError(
            "Gemini response is empty"
        )

    print("Gemini API call succeeded")
    print(f"Latency: {latency_ms:.2f} ms")
    print("Response validated successfully")


if __name__ == "__main__":
    main()
