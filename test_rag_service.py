
import pytest

from rag_service import chunk_text



def test_short_text():
    chunks = chunk_text(
        "Hello world",
        chunk_size=100,
        overlap=20,
    )

    assert len(chunks) == 1
    assert chunks[0].text == "Hello world"



def test_long_text():
    chunks = chunk_text(
        "A" * 2500,
        chunk_size=1000,
        overlap=200,
    )
    assert len(chunks) == 3
    assert [c.start for c in chunks] == [0, 800, 1600]
    assert chunks[-1].end == 2500


def test_overlap():
    chunks = chunk_text(
        "0123456789" * 3,
        chunk_size=10,
        overlap=3,
    )
    assert chunks[0].text[-3:] == chunks[1].text[:3]


def test_empty_text():
    assert chunk_text("") == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("Hello", chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("Hello", chunk_size=10, overlap=10)
