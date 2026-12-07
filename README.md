# RAG Document Assistant

An AI-powered document assistant built with Python, FastAPI, and Google Gemini, deployed on Google Cloud Run.

## Live Demo

**Version: v1.1.0 Secure Public Demo**

[Open RAG Document Assistant](https://rag-document-assistant-702839360047.asia-east1.run.app)

- Region: asia-east1 (Taiwan)
- Access: HTTP Basic Authentication
- Username: demo
- Password: available from the project owner
- Shared daily AI quota: 50 requests

Please use non-sensitive sample documents only.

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
- Google Cloud Firestore
- Docker / Pytest / GitHub Actions

## Deployment

The public demo runs on Google Cloud Run with application-level HTTP Basic Authentication. The original private service remains separate.

## Security and Cost Controls

| Control | Implementation |
|---|---|
| Authentication | HTTP Basic Auth over HTTPS |
| Secrets | Google Secret Manager |
| CSRF | Custom header and origin validation |
| Login rate limit | Failed login response throttling after 10 failures/min per instance |
| AI rate limit | 5 requests/min per instance |
| Daily AI quota | 50 shared requests |
| Quota persistence | Firestore atomic transactions |
| Quota timezone | Asia/Taipei |
| Runtime identity | Dedicated service account |
| Prompt limit | 4,000 characters |
| Question limit | 1,000 characters |
| Output limit | 2,048 tokens |
| Document size | 5 MiB |
| Extracted text limit | 100,000 characters |
| Failure handling | Fail-closed |
| Service max instances | 1 |
| Revision max instances | 1 |

The daily quota persists across container restarts.
AI requests are rejected when the quota backend is unavailable.
Request quotas are not hard billing caps.

## Known Limitations

- Single-document, keyword-based RAG.
- Shared demo credentials.
- Instance-local rate limiting.
- Request quotas are not hard billing caps.
- Provider retries may generate additional API calls.
- High-concurrency testing is pending.
- API key restrictions require further review.
- Resource-exhaustion testing is pending.
- Prompt injection remains a residual risk.

## Future Improvements

- Multi-document RAG
- Embedding-based semantic search
- Vector database integration

## Repository

https://github.com/wenyi0502/llm-inference-platform

## System Architecture

```mermaid
graph TD
    A[Browser] --> B[Cloud Run]
    B --> C[Basic Authentication]
    C --> D[CSRF and Rate Limit]
    D --> E[Firestore Quota]
    E --> F[FastAPI]
    F --> G[RAG Pipeline]
    G --> H[Google Gemini]
    F --> H
    I[Secret Manager] -.-> F
    J[Runtime Service Account] -.-> I
    J -.-> E
```

## Automated Testing

| Test Category | Tests | Status |
|---|---:|---|
| Original regression tests | 48 | Passed |
| Demo authentication | 15 | Passed |
| Rate limiting | 7 | Passed |
| CSRF protection | 14 | Passed |
| Firestore quota logic | 16 | Passed |
| Quota middleware | 12 | Passed |
| AI input and output limits | 13 | Passed |
| Fail-closed authentication | 11 | Passed |
| Total | 136 | Passed |

### Test Results

- Pass rate: 100% (136/136)
- Failed tests: 0
- Execution time: 3.39 seconds
- Environment: Google Cloud Shell (Linux)
- Known warning: Starlette TestClient deprecation

Firestore unit tests use mocked transactions.
Live Firestore persistence was validated separately.

Run the test suite locally:

    python -m pip install -r requirements.txt
    DEMO_AUTH_ENABLED=false DEMO_QUOTA_BACKEND=memory python -m pytest -v

## Performance Benchmarks

> Historical v1.0.0 baseline measurements.
> Benchmarks have not been repeated for v1.1.0.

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

