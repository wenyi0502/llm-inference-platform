import math
import statistics
import time

from rag_service import TextChunk
from retrieval_service import retrieve_chunks

SIZES = [100, 1000, 10000]
ITERATIONS = 100
WARMUP = 10
TOP_K = 3
QUESTION = "Google Cloud Run"


def percentile(values, p):
    ordered = sorted(values)
    index = math.ceil(len(ordered) * p / 100) - 1
    return ordered[max(0, index)]


def create_chunks(size):
    chunks = []

    for i in range(size):
        if i % 10 == 0:
            text = "Google Cloud Run hosts the application."
        else:
            text = "FastAPI provides document processing."

        text = (text * 30)[:1000]

        chunks.append(
            TextChunk(
                chunk_id=i,
                text=text,
                start=i * 1000,
                end=i * 1000 + len(text),
            )
        )

    return chunks


def benchmark_retrieval():
    print("=== RAG Retrieval Benchmark ===")
    print(f"Top-K: {TOP_K}")
    print(f"Iterations: {ITERATIONS}")

    for size in SIZES:
        chunks = create_chunks(size)
        latencies = []

        for _ in range(WARMUP):
            retrieve_chunks(QUESTION, chunks, TOP_K)

        for _ in range(ITERATIONS):
            start = time.perf_counter()

            results = retrieve_chunks(
                question=QUESTION,
                chunks=chunks,
                top_k=TOP_K,
            )

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(elapsed)

            assert [c.chunk_id for c in results] == [0, 10, 20]

        mean = statistics.mean(latencies)

        print(f"\nTotal chunks: {size:,}")
        print(f"Retrieved chunks: {len(results)}")
        print(f"Mean: {mean:.3f} ms")
        print(f"P50: {percentile(latencies, 50):.3f} ms")
        print(f"P95: {percentile(latencies, 95):.3f} ms")
        print(f"P99: {percentile(latencies, 99):.3f} ms")
        print(f"Min: {min(latencies):.3f} ms")
        print(f"Max: {max(latencies):.3f} ms")
        print(f"Throughput: {1000 / mean:.2f} queries/s")
        print("Correctness: PASS")


if __name__ == "__main__":
    benchmark_retrieval()
