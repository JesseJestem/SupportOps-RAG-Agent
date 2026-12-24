from typing import cast
from unittest.mock import Mock

import httpx2
import pytest
from openai import APIConnectionError, OpenAI
from openai.types import CreateEmbeddingResponse, Embedding
from openai.types.create_embedding_response import Usage

from supportops.embeddings.exceptions import (
    EmbeddingRequestError,
    EmbeddingResponseError,
)
from supportops.embeddings.openai_provider import OpenAIEmbeddingProvider

MODEL = "text-embedding-3-small"
DIMENSIONS = 1536


@pytest.fixture
def client() -> Mock:
    return Mock()


@pytest.fixture
def provider(client: Mock) -> OpenAIEmbeddingProvider:
    return OpenAIEmbeddingProvider(
        client=cast(OpenAI, client),
        batch_size=2,
    )


def make_vector(value: float = 0.1) -> list[float]:
    return [value] * DIMENSIONS


def make_response(
    *items: tuple[int, list[float]],
) -> CreateEmbeddingResponse:
    return CreateEmbeddingResponse(
        object="list",
        model=MODEL,
        data=[
            Embedding(object="embedding", index=index, embedding=vector)
            for index, vector in items
        ],
        usage=Usage(prompt_tokens=10, total_tokens=10),
    )


@pytest.mark.parametrize("batch_size", [0, 33])
def test_invalid_batch_size(client: Mock, batch_size: int) -> None:
    with pytest.raises(ValueError):
        OpenAIEmbeddingProvider(
            client=cast(OpenAI, client),
            batch_size=batch_size,
        )


def test_empty_input_skips_api(
    provider: OpenAIEmbeddingProvider,
    client: Mock,
) -> None:
    assert provider.embed_texts([]) == []

    client.embeddings.create.assert_not_called()


@pytest.mark.parametrize(
    "invalid_text",
    [" \n\t ", " hello" * 8192],
    ids=["blank", "token-limit-exceeded"],
)
def test_validate_all_texts_before_api_call(
    provider: OpenAIEmbeddingProvider,
    client: Mock,
    invalid_text: str,
) -> None:
    with pytest.raises(ValueError):
        provider.embed_texts(["First", "Second", invalid_text])

    client.embeddings.create.assert_not_called()


def test_single_embedding_at_token_limit(
    provider: OpenAIEmbeddingProvider,
    client: Mock,
) -> None:
    text = " hello" * 8191
    vector = make_vector()

    client.embeddings.create.return_value = make_response((0, vector))

    assert provider.model == MODEL
    assert provider.dimensions == DIMENSIONS
    assert provider.embed_text(text) == vector

    client.embeddings.create.assert_called_once_with(
        model=MODEL,
        input=[text],
        encoding_format="float",
    )


def test_batch_processing_preserves_order(
    provider: OpenAIEmbeddingProvider,
    client: Mock,
) -> None:
    first = make_vector(0.1)
    second = make_vector(0.2)
    third = make_vector(0.3)

    client.embeddings.create.side_effect = [
        make_response((1, second), (0, first)),
        make_response((0, third)),
    ]

    result = provider.embed_texts([" First ", "Second", "Third"])

    assert result == [first, second, third]

    calls = client.embeddings.create.call_args_list

    assert [call.kwargs["input"] for call in calls] == [
        [" First ", "Second"],
        ["Third"],
    ]


@pytest.mark.parametrize(
    "count,items",
    [
        (1, []),
        (1, [(0, make_vector()), (1, make_vector())]),
        (2, [(0, make_vector()), (0, make_vector())]),
        (1, [(-1, make_vector())]),
        (1, [(1, make_vector())]),
        (1, [(0, make_vector()[:-1])]),
        (1, [(0, make_vector() + [0.1])]),
        (1, [(0, make_vector(float("nan")))]),
        (1, [(0, make_vector(float("inf")))]),
    ],
    ids=[
        "missing-vector",
        "extra-vector",
        "duplicate-index",
        "negative-index",
        "out-of-range-index",
        "short-vector",
        "long-vector",
        "nan",
        "infinity",
    ],
)
def test_invalid_embedding_response(
    provider: OpenAIEmbeddingProvider,
    client: Mock,
    count: int,
    items: list[tuple[int, list[float]]],
) -> None:
    client.embeddings.create.return_value = make_response(*items)

    with pytest.raises(EmbeddingResponseError):
        provider.embed_texts(["Example"] * count)


def test_batch_failure_stops_processing(
    provider: OpenAIEmbeddingProvider,
    client: Mock,
) -> None:
    error = APIConnectionError(
        request=httpx2.Request(
            "POST",
            "https://api.openai.com/v1/embeddings",
        ),
    )

    client.embeddings.create.side_effect = [
        make_response((0, make_vector()), (1, make_vector())),
        error,
    ]

    with pytest.raises(EmbeddingRequestError) as exc_info:
        provider.embed_texts(["A", "B", "C", "D", "E"])

    assert exc_info.value.__cause__ is error
    assert client.embeddings.create.call_count == 2