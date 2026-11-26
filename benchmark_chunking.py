import statistics
import time

from rag_service import chunk_text
from benchmark import percentile

SIZES = [10_000, 100_000, 1_000_000]
ITERATIONS = 100
WARMUP = 10
CHUNK_SIZE = 1000
OVERLAP = 200


def benchmark_chunking():
    print("=== Text Chunking Benchmark ===")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Overlap: {OVERLAP}")
    print(f"Iterations: {ITERATIONS}")

    for size in SIZES:
        text = ("FastAPI Google Gemini RAG. " * size)[:size]
        latencies = []

        for _ in range(WARMUP):
            chunk_text(text, CHUNK_SIZE, OVERLAP)

        for _ in range(ITERATIONS):
            start = time.perf_counter()

            chunks = chunk_text(
                text,
                chunk_size=CHUNK_SIZE,
                overlap=OVERLAP,
            )

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(elapsed)

        mean = statistics.mean(latencies)

        print(f"\nDocument size: {size:,} characters")
        print(f"Chunks: {len(chunks)}")
        print(f"Mean: {mean:.3f} ms")
        print(f"P50: {percentile(latencies, 50):.3f} ms")
        print(f"P95: {percentile(latencies, 95):.3f} ms")
        print(f"P99: {percentile(latencies, 99):.3f} ms")
        print(f"Min: {min(latencies):.3f} ms")
        print(f"Max: {max(latencies):.3f} ms")
        print(f"Throughput: {size / (mean / 1000):,.0f} chars/s")


if __name__ == "__main__":
    benchmark_chunking()
