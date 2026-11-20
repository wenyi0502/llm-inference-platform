
import pytest

from rag_service import TextChunk
from retrieval_service import retrieve_chunks


@pytest.fixture
def chunks():
    return [
        TextChunk(0, "FastAPI is the backend framework.", 0, 33),
        TextChunk(1, "Google Cloud Run hosts the application.", 33, 72),
        TextChunk(2, "Gemini provides AI model responses.", 72, 107),
    ]


def test_retrieve_backend(chunks):
    results = retrieve_chunks(
        "Which backend framework is used?",
        chunks,
    )
    assert results[0].chunk_id == 0


def test_retrieve_cloud(chunks):
    results = retrieve_chunks(
        "Google Cloud Run",
        chunks,
    )
    assert results[0].chunk_id == 1


def test_retrieve_gemini(chunks):
    results = retrieve_chunks(
        "Which Gemini model is used?",
        chunks,
    )
    assert results[0].chunk_id == 2


def test_no_matching_keywords(chunks):
    results = retrieve_chunks("elephant zebra", chunks)
    assert results == []


def test_top_k(chunks):
    results = retrieve_chunks(
        "application backend Gemini",
        chunks,
        top_k=2,
    )
    assert len(results) == 2


def test_invalid_top_k(chunks):
    with pytest.raises(ValueError):
        retrieve_chunks("FastAPI", chunks, top_k=0)
