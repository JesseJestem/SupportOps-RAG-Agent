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
from supportops.embeddings.openai_provider import (
    OpenAIEmbeddingProvider,
)
from supportops.embeddings.provider import EmbeddingProvider


@pytest.fixture
def client() -> Mock:
    return Mock()


@pytest.fixture
def provider(client: Mock) -> OpenAIEmbeddingProvider:
    return OpenAIEmbeddingProvider(
        client=cast(OpenAI, client),
    )


def test_provider_configuration(
    provider: OpenAIEmbeddingProvider,
) -> None:
    contract: EmbeddingProvider = provider

    assert contract.model == "text-embedding-3-small"
    assert contract.dimensions == 1536


@pytest.mark.parametrize("batch_size", [0, -1, 33, 100])
def test_invalid_batch_size(
    client: Mock,
    batch_size: int,
) -> None:
    with pytest.raises(ValueError):
        OpenAIEmbeddingProvider(
            client=cast(OpenAI, client),
            batch_size=batch_size,
        )

    client.embeddings.create.assert_not_called()


def test_empty_text_list(
    provider: OpenAIEmbeddingProvider,
    client: Mock,
) -> None:
    assert provider.embed_texts([]) == []

    client.embeddings.create.assert_not_called()


@pytest.mark.parametrize(
    "text",
    ["", " \n\t "],
    ids=["empty", "whitespace-only"],
)
def test_reject_blank_text(
    provider: OpenAIEmbeddingProvider,
    client: Mock,
    text: str,
) -> None:
    with pytest.raises(ValueError):
        provider.embed_text(text)

    client.embeddings.create.assert_not_called()


def test_reject_text_exceeding_token_limit(
    provider: OpenAIEmbeddingProvider,
    client: Mock,
) -> None:
    text = " hello" * 8192

    with pytest.raises(ValueError):
        provider.embed_text(text)

    client.embeddings.create.assert_not_called()


def test_validate_all_texts_before_api_call(
    client: Mock,
) -> None:
    provider = OpenAIEmbeddingProvider(
        client=cast(OpenAI, client),
        batch_size=2,
    )

    texts = [
        "Valid text A",
        "Valid text B",
        "Valid text C",
        "",
    ]

    with pytest.raises(ValueError):
        provider.embed_texts(texts)

    client.embeddings.create.assert_not_called()


def make_vector(value: float = 0.1) -> list[float]:
    return [value] * 1536


def make_response(
    *items: tuple[int, list[float]],
) -> CreateEmbeddingResponse:
    return CreateEmbeddingResponse(
        object="list",
        model="text-embedding-3-small",
        data=[
            Embedding(
                object="embedding",
                index=index,
                embedding=vector,
            )
            for index, vector in items
        ],
        usage=Usage(
            prompt_tokens=10,
            total_tokens=10,
        ),
    )


def test_embed_single_text(
    provider: OpenAIEmbeddingProvider,
    client: Mock,
) -> None:
    vector = make_vector(0.1)

    client.embeddings.create.return_value = make_response(
        (0, vector),
    )

    result = provider.embed_text(" Refund policy ")

    assert result == vector

    client.embeddings.create.assert_called_once_with(
        model="text-embedding-3-small",
        input=[" Refund policy "],
        encoding_format="float",
    )


def test_restore_response_order(
    provider: OpenAIEmbeddingProvider,
    client: Mock,
) -> None:
    first = make_vector(0.1)
    second = make_vector(0.2)
    third = make_vector(0.3)

    client.embeddings.create.return_value = make_response(
        (2, third),
        (0, first),
        (1, second),
    )

    result = provider.embed_texts(
        ["First", "Second", "Third"],
    )

    assert result == [first, second, third]


def test_batch_processing(client: Mock) -> None:
    provider = OpenAIEmbeddingProvider(
        client=cast(OpenAI, client),
        batch_size=2,
    )

    vectors = [make_vector(float(index)) for index in range(5)]

    client.embeddings.create.side_effect = [
        make_response(
            (0, vectors[0]),
            (1, vectors[1]),
        ),
        make_response(
            (0, vectors[2]),
            (1, vectors[3]),
        ),
        make_response(
            (0, vectors[4]),
        ),
    ]

    result = provider.embed_texts(
        ["A", "B", "C", "D", "E"],
    )

    assert result == vectors
    assert client.embeddings.create.call_count == 3

    calls = client.embeddings.create.call_args_list

    assert [call.kwargs["input"] for call in calls] == [
        ["A", "B"],
        ["C", "D"],
        ["E"],
    ]

    for call in calls:
        assert call.kwargs["model"] == provider.model
        assert call.kwargs["encoding_format"] == "float"


@pytest.mark.parametrize(
    "items",
    [
        [],
        [(0, make_vector()), (1, make_vector())],
        [(0, [0.1] * 100)],
        [(0, [0.1] * 1537)],
        [(-1, make_vector())],
        [(1, make_vector())],
        [(0, make_vector(float("nan")))],
        [(0, make_vector(float("inf")))],
        [(0, make_vector(float("-inf")))],
    ],
    ids=[
        "missing-vector",
        "extra-vector",
        "short-dimensions",
        "long-dimensions",
        "negative-index",
        "out-of-range-index",
        "nan",
        "positive-infinity",
        "negative-infinity",
    ],
)
def test_invalid_response(
    provider: OpenAIEmbeddingProvider,
    client: Mock,
    items: list[tuple[int, list[float]]],
) -> None:
    client.embeddings.create.return_value = make_response(*items)

    with pytest.raises(EmbeddingResponseError):
        provider.embed_text("Hello")


def test_duplicate_response_indices(
    provider: OpenAIEmbeddingProvider,
    client: Mock,
) -> None:
    client.embeddings.create.return_value = make_response(
        (0, make_vector(0.1)),
        (0, make_vector(0.2)),
    )

    with pytest.raises(EmbeddingResponseError):
        provider.embed_texts(["First", "Second"])


def test_accept_maximum_token_count(
    provider: OpenAIEmbeddingProvider,
    client: Mock,
) -> None:
    text = " hello" * 8191
    vector = make_vector()

    client.embeddings.create.return_value = make_response(
        (0, vector),
    )

    assert provider.embed_text(text) == vector

    client.embeddings.create.assert_called_once_with(
        model=provider.model,
        input=[text],
        encoding_format="float",
    )


def test_api_error_translation(
    provider: OpenAIEmbeddingProvider,
    client: Mock,
) -> None:
    original_error = APIConnectionError(
        request=httpx2.Request(
            "POST",
            "https://api.openai.com/v1/embeddings",
        ),
    )

    client.embeddings.create.side_effect = original_error

    with pytest.raises(EmbeddingRequestError) as exc_info:
        provider.embed_text("Hello")

    assert exc_info.value.__cause__ is original_error


def test_failure_in_later_batch(client: Mock) -> None:
    provider = OpenAIEmbeddingProvider(
        client=cast(OpenAI, client),
        batch_size=1,
    )

    original_error = APIConnectionError(
        request=httpx2.Request(
            "POST",
            "https://api.openai.com/v1/embeddings",
        ),
    )

    client.embeddings.create.side_effect = [
        make_response((0, make_vector())),
        original_error,
    ]

    with pytest.raises(EmbeddingRequestError) as exc_info:
        provider.embed_texts(["First", "Second", "Third"])

    assert exc_info.value.__cause__ is original_error
    assert client.embeddings.create.call_count == 2
