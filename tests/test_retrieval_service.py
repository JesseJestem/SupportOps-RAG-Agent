from typing import cast
from unittest.mock import Mock

import pytest

from supportops.embeddings.exceptions import (
    EmbeddingError,
    EmbeddingRequestError,
    EmbeddingResponseError,
)
from supportops.embeddings.provider import EmbeddingProvider
from supportops.services.exceptions import RetrievalError
from supportops.services.retrieval import RetrievalService
from supportops.storage.models import SearchHit
from supportops.storage.protocols import VectorSearchStore


@pytest.fixture
def provider() -> Mock:
    mock = Mock(spec_set=EmbeddingProvider)
    mock.model = "test-model"
    mock.dimensions = 3
    mock.embed_text.return_value = [0.2, 0.3, 0.4]
    return mock


@pytest.fixture
def store() -> Mock:
    mock = Mock(spec_set=VectorSearchStore)
    mock.embedding_model = "test-model"
    mock.dimensions = 3
    mock.query.return_value = []
    return mock


def make_service(provider: Mock, store: Mock) -> RetrievalService:
    return RetrievalService(
        provider=cast(EmbeddingProvider, provider),
        store=cast(VectorSearchStore, store),
    )


@pytest.fixture
def service(provider: Mock, store: Mock) -> RetrievalService:
    return make_service(provider, store)


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("embedding_model", "another-model"),
        ("dimensions", 4),
    ],
)
def test_incompatible_dependencies(
    provider: Mock,
    store: Mock,
    attribute: str,
    value: str | int,
) -> None:
    setattr(store, attribute, value)

    with pytest.raises(ValueError):
        make_service(provider, store)


@pytest.mark.parametrize(
    "query,top_k,category",
    [
        ("   ", 5, None),
        ("a" * 2001, 5, None),
        (None, 5, None),
        ("Hello", 0, None),
        ("Hello", 21, None),
        ("Hello", True, None),
        ("Hello", "5", None),
        ("Hello", 5, "   "),
        ("Hello", 5, 123),
    ],
    ids=[
        "blank-query",
        "query-too-long",
        "invalid-query-type",
        "top-k-too-small",
        "top-k-too-large",
        "boolean-top-k",
        "string-top-k",
        "blank-category",
        "invalid-category-type",
    ],
)
def test_invalid_input_stops_retrieval(
    service: RetrievalService,
    provider: Mock,
    store: Mock,
    query: object,
    top_k: object,
    category: object,
) -> None:
    with pytest.raises(ValueError):
        service.retrieve(
            query=cast(str, query),
            top_k=cast(int, top_k),
            category=cast(str | None, category),
        )

    provider.embed_text.assert_not_called()
    store.query.assert_not_called()


@pytest.mark.parametrize(
    "length,top_k",
    [(1, 1), (2000, 20)],
    ids=["minimum", "maximum"],
)
def test_normalize_and_forward_arguments(
    service: RetrievalService,
    provider: Mock,
    store: Mock,
    length: int,
    top_k: int,
) -> None:
    query = "a" * length

    result = service.retrieve(
        query=f"  {query}  ",
        top_k=top_k,
        category="  account  ",
    )

    assert result == []

    provider.embed_text.assert_called_once_with(query)

    store.query.assert_called_once_with(
        embedding=provider.embed_text.return_value,
        top_k=top_k,
        category="account",
    )


def test_default_retrieval_preserves_results(
    service: RetrievalService,
    provider: Mock,
    store: Mock,
) -> None:
    first = Mock(spec=SearchHit, distance=0.9)
    second = Mock(spec=SearchHit, distance=0.1)

    store.query.return_value = [first, second]

    result = service.retrieve("Password reset")

    assert result == [first, second]

    provider.embed_text.assert_called_once_with("Password reset")

    store.query.assert_called_once_with(
        embedding=provider.embed_text.return_value,
        top_k=5,
        category=None,
    )


@pytest.mark.parametrize(
    "error_type",
    [EmbeddingRequestError, EmbeddingResponseError],
)
def test_embedding_error_is_wrapped(
    service: RetrievalService,
    provider: Mock,
    store: Mock,
    error_type: type[EmbeddingError],
) -> None:
    error = error_type("Embedding failure")
    provider.embed_text.side_effect = error

    with pytest.raises(RetrievalError) as exc_info:
        service.retrieve("Password reset")

    assert exc_info.value.__cause__ is error
    store.query.assert_not_called()


def test_provider_value_error_is_preserved(
    service: RetrievalService,
    provider: Mock,
    store: Mock,
) -> None:
    error = ValueError("Token limit exceeded")
    provider.embed_text.side_effect = error

    with pytest.raises(ValueError) as exc_info:
        service.retrieve("Password reset")

    assert exc_info.value is error
    store.query.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("Database unavailable"),
        ValueError("Invalid stored embedding"),
    ],
)
def test_vector_search_error_is_wrapped(
    service: RetrievalService,
    store: Mock,
    error: Exception,
) -> None:
    store.query.side_effect = error

    with pytest.raises(RetrievalError) as exc_info:
        service.retrieve("Password reset")

    assert exc_info.value.__cause__ is error
