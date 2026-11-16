
import re

from rag_service import TextChunk


def tokenize(text: str) -> set[str]:
    """Extract lowercase words for keyword matching."""
    return set(re.findall(r"\w+", text.lower()))


def retrieve_chunks(
    question: str,
    chunks: list[TextChunk],
    top_k: int = 3,
) -> list[TextChunk]:
    """Return chunks ranked by keyword overlap."""

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    question_words = tokenize(question)

    if not question_words:
        return []

    scored_chunks = []

    for chunk in chunks:
        chunk_words = tokenize(chunk.text)
        score = len(question_words & chunk_words)

        if score > 0:
            scored_chunks.append((score, chunk))

    scored_chunks.sort(
        key=lambda item: (-item[0], item[1].chunk_id)
    )

    return [
        chunk
        for _, chunk in scored_chunks[:top_k]
    ]
