import math
import statistics
import time

from fastapi.testclient import TestClient
from main import app

REQUESTS = 1000
WARMUP = 20


def percentile(values, p):
    ordered = sorted(values)
    index = math.ceil(len(ordered) * p / 100) - 1
    return ordered[max(0, index)]


def benchmark():
    latencies = []
    errors = 0

    with TestClient(app) as client:
        for _ in range(WARMUP):
            client.get("/health")

        start = time.perf_counter()

        for _ in range(REQUESTS):
            request_start = time.perf_counter()
            response = client.get("/health")
            elapsed = (
                time.perf_counter() - request_start
            ) * 1000

            latencies.append(elapsed)

            if response.status_code != 200:
                errors += 1

        duration = time.perf_counter() - start

    print("=== API Performance Benchmark ===")
    print("Endpoint: GET /health")
    print(f"Requests: {REQUESTS}")
    print(f"Errors: {errors}")
    print(f"Error rate: {errors / REQUESTS * 100:.2f}%")
    print(f"Mean: {statistics.mean(latencies):.3f} ms")
    print(f"P50: {percentile(latencies, 50):.3f} ms")
    print(f"P95: {percentile(latencies, 95):.3f} ms")
    print(f"P99: {percentile(latencies, 99):.3f} ms")
    print(f"Min: {min(latencies):.3f} ms")
    print(f"Max: {max(latencies):.3f} ms")
    print(f"Throughput: {REQUESTS / duration:.2f} req/s")


if __name__ == "__main__":
    benchmark()
