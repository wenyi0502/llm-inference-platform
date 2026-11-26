# RAG Document Assistant

An AI-powered document assistant built with Python, FastAPI, and Google Gemini, deployed on Google Cloud Run.

## Features

- PDF and TXT document upload
- AI-powered document summarization
- RAG question answering with source references
- Handling questions without supporting evidence
- Web-based user interface

## Tech Stack

- Python / FastAPI
- Google Gemini
- Keyword-based RAG
- Google Cloud Run
- Google Secret Manager
- Docker / Pytest / GitHub Actions

## Deployment

Deployed on Google Cloud Run with authentication required.

## Future Improvements

- Multi-document RAG
- Embedding-based semantic search
- Vector database integration

## Repository

https://github.com/wenyi0502/llm-inference-platform

## System Architecture

```mermaid
graph TD
    A[User / Web UI] --> B[FastAPI on Cloud Run]
    B --> C[PDF / TXT Extraction]
    C --> D[Text Chunking]
    D --> E[Keyword Retrieval]
    E --> F[Context and Prompt]
    F --> G[Google Gemini]
    H[Secret Manager] --> B
    G --> I[AI Answer]
    E --> J[Source References]
    I --> K[Web UI Results]
    J --> K
```




## Automated Testing

The project includes 48 automated tests across
seven test modules.

| Test Module | Tests | Status |
|---|---:|---|
| Document Processing | 13 | Passed |
| Document Q&A | 7 | Passed |
| Core API | 6 | Passed |
| RAG API | 6 | Passed |
| Text Chunking | 6 | Passed |
| Keyword Retrieval | 6 | Passed |
| Web UI | 4 | Passed |
| Total | 48 | Passed |

### Test Results

- Pass rate: 100% (48/48)
- Failed tests: 0
- Execution time: 3.05 seconds
- Python: 3.12.3
- Pytest: 9.2.0
- Environment: Google Cloud Shell (Linux)
- Known warning: Starlette TestClient deprecation

Run the test suite locally:

    python -m pip install -r requirements.txt
    python -m pytest -v


## Performance Benchmarks

Benchmarks were conducted using Google Cloud Shell
and an authenticated Google Cloud Run deployment.

### Local API Performance

| Metric | Result |
|---|---:|
| Endpoint | GET /health |
| Requests | 1,000 |
| Error Rate | 0% |
| Mean | 3.390 ms |
| P50 | 3.314 ms |
| P95 | 3.751 ms |
| P99 | 4.995 ms |
| Throughput | 294.88 req/s |

### Text Chunking Performance

| Characters | Chunks | Mean | P99 |
|---:|---:|---:|---:|
| 10,000 | 13 | 0.017 ms | 0.043 ms |
| 100,000 | 125 | 0.152 ms | 0.225 ms |
| 1,000,000 | 1,250 | 1.824 ms | 2.138 ms |

Configuration: chunk size 1,000 characters,
overlap 200 characters, 100 iterations per size.

### RAG Retrieval Performance

| Chunks | Mean | P99 | Queries/sec |
|---:|---:|---:|---:|
| 100 | 3.599 ms | 4.341 ms | 277.88 |
| 1,000 | 39.854 ms | 45.588 ms | 25.09 |
| 10,000 | 390.882 ms | 486.448 ms | 2.56 |

- Top-K: 3
- Iterations: 100 per dataset
- Correctness checks: 300/300 passed

### Gemini Inference Performance

| Metric | Backend | End-to-End |
|---|---:|---:|
| Mean | 3022.739 ms | 3090.753 ms |
| P50 | 2836.439 ms | 2905.082 ms |
| P95 | 4442.212 ms | 4502.884 ms |
| Min | 2355.431 ms | 2415.190 ms |
| Max | 4442.212 ms | 4502.884 ms |

- Requests: 10 sequential requests
- Success Rate: 100%
- Failed Requests: 0

### Cloud Run Performance

| Metric | All Requests | Excluding First |
|---|---:|---:|
| Requests | 100 | 99 |
| Mean | 177.929 ms | 63.577 ms |
| P50 | 61.016 ms | 61.016 ms |
| P95 | 79.447 ms | 79.447 ms |
| P99 | 112.745 ms | 112.745 ms |
| Max | 11498.801 ms | 112.745 ms |
| Success Rate | 100% | 100% |

### Engineering Observations

- Text chunking showed approximately linear scaling
  across the tested synthetic input sizes.
- Keyword retrieval latency increased with dataset size.
- The first Cloud Run health request took 11.499 seconds,
  suggesting a possible cold start.
- Subsequent health requests averaged 63.577 ms.
- Gemini requests averaged 3.091 seconds end-to-end.

### Benchmark Limitations

- Local API tests use an in-process FastAPI TestClient.
- Chunking and retrieval tests use synthetic datasets.
- Retrieval correctness checks do not measure semantic accuracy.
- Gemini results are based on only 10 sequential requests.
- Percentiles use the nearest-rank method.
- Cold start attribution requires confirmation from logs.
- Results are baseline measurements, not production SLAs
  or maximum concurrent capacity.

### Reproduce Local Benchmarks

    python benchmark.py
    python benchmark_chunking.py
    python benchmark_retrieval.py


## Demo

### Web Interface

![Web Interface](.github/docs/images/web-interface.png)

### Document Summarization

![Document Summary](.github/docs/images/document-summary.png)

### RAG Question Answering

![RAG Question Answering](.github/docs/images/rag-qa.png)

