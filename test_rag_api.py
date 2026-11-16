
from fastapi.testclient import TestClient

import main


client = TestClient(main.app)


def upload(question, text):
    return client.post(
        "/documents/ask-rag",
        files={
            "file": (
                "sample.txt",
                text.encode("utf-8"),
                "text/plain",
            )
        },
        data={"question": question},
    )


def test_rag_success(monkeypatch):
    monkeypatch.setattr(
        main.inference,
        "generate_response",
        lambda prompt: "FastAPI is used.",
    )

    response = upload(
        "Which backend framework is used?",
        "FastAPI is the backend framework.",
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == "FastAPI is used."
    assert len(data["sources"]) >= 1
    assert data["sources"][0]["chunk_id"] == 0
    assert data["latency_ms"] >= 0


def test_rag_no_match(monkeypatch):
    def unexpected_call(prompt):
        raise AssertionError(
            "Gemini should not be called"
        )

    monkeypatch.setattr(
        main.inference,
        "generate_response",
        unexpected_call,
    )

    response = upload(
        "elephant zebra",
        "FastAPI is the backend framework.",
    )

    assert response.status_code == 200
    assert response.json()["sources"] == []


def test_rag_empty_question():
    response = upload(
        "   ",
        "FastAPI is the backend framework.",
    )

    assert response.status_code == 400


def test_rag_invalid_file():
    response = client.post(
        "/documents/ask-rag",
        files={
            "file": (
                "sample.csv",
                b"hello",
                "text/csv",
            )
        },
        data={"question": "What is this?"},
    )

    assert response.status_code == 400


def test_rag_inference_unavailable(monkeypatch):
    def unavailable(prompt):
        raise RuntimeError("AI unavailable")

    monkeypatch.setattr(
        main.inference,
        "generate_response",
        unavailable,
    )

    response = upload(
        "Which backend framework is used?",
        "FastAPI is the backend framework.",
    )

    assert response.status_code == 503


def test_rag_provider_failure(monkeypatch):
    def provider_failure(prompt):
        raise Exception("Provider error")

    monkeypatch.setattr(
        main.inference,
        "generate_response",
        provider_failure,
    )

    response = upload(
        "Which backend framework is used?",
        "FastAPI is the backend framework.",
    )

    assert response.status_code == 502
