import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from supportops.embeddings.exceptions import EmbeddingRequestError
from supportops.llm.exceptions import (
    LLMError,
    LLMIncompleteResponseError,
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
)
from supportops.llm.models import LLMResult
from supportops.prompts.models import PromptResult
from supportops.storage.chroma_store import ChromaVectorStore

from .fakes import (
    ACCOUNT,
    BILLING,
    PASSWORD,
    REFUND,
    FakeEmbeddingProvider,
    FakeLLMProvider,
    respond,
)

PRIVATE = "private-upstream-details"


def check_recovery(client: TestClient, llm: FakeLLMProvider) -> None:
    response = client.post("/chat", json={"message": REFUND})
    assert response.status_code == 200
    assert response.json() == {
        "answer": "Refund instructions. [Source 1]",
        "sources": [f"Source 1: {BILLING}"],
    }
    payload = json.loads(llm.prompts[-1].user_message)
    assert payload["question"] == REFUND
    assert BILLING in payload["context"]
    assert ACCOUNT not in payload["context"]


@pytest.mark.parametrize("stage", ["embedding", "store"])
def test_retrieval_failure(
    rag_client: TestClient,
    embedding_provider: FakeEmbeddingProvider,
    llm_provider: FakeLLMProvider,
    seeded_store: ChromaVectorStore,
    stage: str,
) -> None:
    if stage == "embedding":
        embedding_provider.error = EmbeddingRequestError(PRIVATE)
    with patch.object(seeded_store, "query", side_effect=RuntimeError(PRIVATE)) as search:
        response = rag_client.post("/chat", json={"message": PASSWORD})
        if stage == "embedding":
            search.assert_not_called()
        else:
            search.assert_called_once()
    assert response.status_code == 503
    assert response.json() == {"detail": "Service temporarily unavailable"}
    assert PRIVATE not in response.text
    assert embedding_provider.calls == [PASSWORD]
    assert not llm_provider.prompts
    embedding_provider.error = None
    check_recovery(rag_client, llm_provider)
    assert embedding_provider.calls == [PASSWORD, REFUND]
    assert len(llm_provider.prompts) == 1


@pytest.mark.parametrize(
    "error,code",
    [
        (LLMRequestError, 503),
        (LLMResponseError, 502),
        (LLMIncompleteResponseError, 502),
        (LLMRefusalError, 200),
    ],
)
def test_generation_failure(
    rag_client: TestClient, llm_provider: FakeLLMProvider, error: type[LLMError], code: int
) -> None:
    def fail(prompt: PromptResult) -> LLMResult:
        raise error(PRIVATE)

    llm_provider.behavior = fail
    response = rag_client.post("/chat", json={"message": PASSWORD})
    assert response.status_code == code
    assert PRIVATE not in response.text
    assert len(llm_provider.prompts) == 1
    if code == 200:
        assert response.json() == {"answer": "I cannot assist with this request.", "sources": []}
    elif code == 502:
        assert response.json() == {"detail": "Invalid response from upstream service"}
    else:
        assert response.json() == {"detail": "Service temporarily unavailable"}
    llm_provider.behavior = respond
    check_recovery(rag_client, llm_provider)
    assert len(llm_provider.prompts) == 2


@pytest.mark.parametrize("payload", [{}, {"message": "  "}, {"message": PASSWORD, "top_k": True}])
def test_invalid_request(
    rag_client: TestClient,
    embedding_provider: FakeEmbeddingProvider,
    llm_provider: FakeLLMProvider,
    payload: dict[str, object],
) -> None:
    response = rag_client.post("/chat", json=payload)
    assert response.status_code == 422
    assert not embedding_provider.calls
    assert not llm_provider.prompts
