import json

import pytest
from fastapi.testclient import TestClient

from supportops.answers.validator import ABSTENTION_MESSAGE
from supportops.ingestion.models import Chunk
from supportops.llm.models import LLMStatus
from supportops.storage.chroma_store import ChromaVectorStore

from .fakes import (
    ACCOUNT,
    BILLING,
    BOTH,
    JAPANESE,
    PASSWORD,
    UNKNOWN,
    FakeEmbeddingProvider,
    FakeLLMProvider,
    result,
)


def test_japanese_question_reaches_the_right_document(
    rag_client: TestClient,
    embedding_provider: FakeEmbeddingProvider,
    llm_provider: FakeLLMProvider,
    sample_chunks: list[Chunk],
) -> None:
    response = rag_client.post("/chat", json={"message": f"  {JAPANESE}  "})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "再設定の手順です。 [Source 1]",
        "sources": [f"Source 1: {ACCOUNT}"],
    }
    assert embedding_provider.calls == [JAPANESE]
    (prompt,) = llm_provider.prompts
    payload = json.loads(prompt.user_message)
    assert payload["question"] == JAPANESE
    for chunk in sample_chunks:
        assert (chunk.content in payload["context"]) == (chunk.source == ACCOUNT)


@pytest.mark.parametrize(
    "top_k,budget,expected",
    [
        (1, 2000, [ACCOUNT]),
        (3, 2000, [ACCOUNT, BILLING]),
        (3, 100, [BILLING]),
    ],
)
def test_context_selection(
    rag_client: TestClient,
    llm_provider: FakeLLMProvider,
    top_k: int,
    budget: int,
    expected: list[str],
) -> None:
    response = rag_client.post("/chat", json={"message": BOTH, "top_k": top_k})
    assert response.status_code == 200
    assert response.json() == {
        "answer": "Both topics. [Source 1]",
        "sources": [f"Source 1: {expected[0]}"],
    }
    (prompt,) = llm_provider.prompts
    payload = json.loads(prompt.user_message)
    assert payload["allowed_sources"] == [f"Source {i}" for i in range(1, len(expected) + 1)]
    lines = payload["context"].splitlines()
    sources = [line.removeprefix("Source: ") for line in lines if line.startswith("Source: ")]
    assert sources == expected


def test_citation_order_and_duplicates(
    rag_client: TestClient, llm_provider: FakeLLMProvider
) -> None:
    answer = "Refund. [Source 2] Reset. [Source 1] Again. [Source 2]"
    llm_provider.behavior = lambda prompt: result(answer)
    response = rag_client.post("/chat", json={"message": BOTH})
    assert response.status_code == 200
    assert response.json() == {
        "answer": answer,
        "sources": [f"Source 2: {BILLING}", f"Source 1: {ACCOUNT}"],
    }


@pytest.mark.parametrize(
    "question,budget,empty",
    [
        (PASSWORD, 2000, True),
        (UNKNOWN, 2000, False),
        (BOTH, 1, False),
    ],
    ids=["empty-store", "threshold", "budget"],
)
def test_early_abstention(
    rag_client: TestClient,
    seeded_store: ChromaVectorStore,
    sample_chunks: list[Chunk],
    embedding_provider: FakeEmbeddingProvider,
    llm_provider: FakeLLMProvider,
    question: str,
    budget: int,
    empty: bool,
) -> None:
    if empty:
        seeded_store.delete_chunks([c.chunk_id for c in sample_chunks])
        assert seeded_store.count() == 0
    response = rag_client.post("/chat", json={"message": question})
    assert response.status_code == 200
    assert response.json() == {"answer": ABSTENTION_MESSAGE, "sources": []}
    assert embedding_provider.calls == [question]
    assert llm_provider.prompts == []


@pytest.mark.parametrize(
    "status,citation",
    [
        ("abstained", "[Source 1]"),
        ("answered", ""),
        ("answered", "[Source 1] [Source 2]"),
    ],
    ids=["model", "missing", "mixed-filtered-source"],
)
def test_rejected_output(
    rag_client: TestClient, llm_provider: FakeLLMProvider, status: LLMStatus, citation: str
) -> None:
    llm_provider.behavior = lambda prompt: result(f"UNTRUSTED {citation}", status)
    response = rag_client.post("/chat", json={"message": PASSWORD, "top_k": 3})
    assert response.status_code == 200
    assert response.json() == {"answer": ABSTENTION_MESSAGE, "sources": []}
    (prompt,) = llm_provider.prompts
    assert json.loads(prompt.user_message)["allowed_sources"] == ["Source 1"]
