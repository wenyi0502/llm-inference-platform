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



