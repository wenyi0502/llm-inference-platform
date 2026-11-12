
from pathlib import Path

from fastapi.testclient import TestClient

from main import app


client = TestClient(app)

BASE_DIR = Path(__file__).resolve().parent


def test_homepage_returns_html():
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_document_qa_ui_exists():
    response = client.get("/")

    assert response.status_code == 200

    html = response.text

    assert 'id="qaForm"' in html
    assert 'id="qaFile"' in html
    assert 'id="qaQuestion"' in html
    assert 'id="qaButton"' in html
    assert 'id="qaResult"' in html


def test_document_qa_uses_correct_endpoint():
    html = (
        BASE_DIR / "templates" / "index.html"
    ).read_text(encoding="utf-8")

    assert 'fetch("/documents/ask"' in html
    assert 'formData.append("file", file)' in html
    assert 'formData.append("question", question)' in html


def test_existing_summary_ui_preserved():
    response = client.get("/")

    assert response.status_code == 200
    assert 'id="summarizeBtn"' in response.text
