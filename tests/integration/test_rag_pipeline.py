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
    REFUND,
    SECURITY,
    TWO_FA,
    UNKNOWN,
    FakeEmbeddingProvider,
    FakeLLMProvider,
    result,
)


@pytest.mark.parametrize(
    "question,source,answer",
    [
        (PASSWORD, ACCOUNT, "Reset instructions. [Source 1]"),
        (REFUND, BILLING, "Refund instructions. [Source 1]"),
        (TWO_FA, SECURITY, "2FA instructions. [Source 1]"),
        (JAPANESE, ACCOUNT, "再設定の手順です。 [Source 1]"),
    ],
)
def test_topic(
    rag_client: TestClient,
    embedding_provider: FakeEmbeddingProvider,
    llm_provider: FakeLLMProvider,
    sample_chunks: list[Chunk],
    question: str,
    source: str,
    answer: str,
) -> None:
    response = rag_client.post("/chat", json={"message": f"  {question}  "})
    assert response.status_code == 200
    assert response.json() == {"answer": answer, "sources": [f"Source 1: {source}"]}
    assert embedding_provider.calls == [question]
    assert len(llm_provider.prompts) == 1
    payload = json.loads(llm_provider.prompts[0].user_message)
    assert payload["question"] == question
    assert payload["allowed_sources"] == ["Source 1"]
    assert payload["context"].startswith("[Source 1]\n")
    for chunk in sample_chunks:
        expected = chunk.source == source
        assert (chunk.source in payload["context"]) == expected
        assert (chunk.content in payload["context"]) == expected


@pytest.mark.parametrize(
    "top_k,budget,expected",
    [
        (1, 2000, [ACCOUNT]),
        (2, 2000, [ACCOUNT, BILLING]),
        (3, 2000, [ACCOUNT, BILLING]),
        (3, 100, [BILLING]),
    ],
)
def test_selection(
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
    assert len(llm_provider.prompts) == 1
    payload = json.loads(llm_provider.prompts[0].user_message)
    labels = [f"Source {i}" for i in range(1, len(expected) + 1)]
    assert payload["allowed_sources"] == labels
    blocks = payload["context"].split("\n\n")
    for block, label, path in zip(blocks, labels, expected, strict=True):
        assert block.startswith(f"[{label}]\n")
        assert f"Source: {path}\n" in block
    for path in {ACCOUNT, BILLING, SECURITY} - set(expected):
        assert path not in payload["context"]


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
        ("answered", "[Source 0]"),
        ("answered", "[Source 1"),
        ("answered", "[Source 2]"),
        ("answered", "[Source 1] [Source 9]"),
    ],
    ids=["model", "missing", "zero", "malformed", "filtered-source", "mixed"],
)
def test_rejected_output(
    rag_client: TestClient, llm_provider: FakeLLMProvider, status: LLMStatus, citation: str
) -> None:
    llm_provider.behavior = lambda prompt: result(f"UNTRUSTED {citation}", status)
    response = rag_client.post("/chat", json={"message": PASSWORD, "top_k": 3})
    assert response.status_code == 200
    assert response.json() == {"answer": ABSTENTION_MESSAGE, "sources": []}
    assert "UNTRUSTED" not in response.text
    assert len(llm_provider.prompts) == 1
    assert json.loads(llm_provider.prompts[0].user_message)["allowed_sources"] == ["Source 1"]
