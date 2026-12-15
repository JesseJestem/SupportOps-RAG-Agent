from typing import cast
from unittest.mock import Mock
from uuid import uuid4

import chromadb
import pytest

from supportops.embeddings.exceptions import (
    EmbeddingError,
    EmbeddingRequestError,
    EmbeddingResponseError,
)
from supportops.embeddings.provider import EmbeddingProvider
from supportops.ingestion.models import Chunk
from supportops.services.exceptions import RetrievalError
from supportops.services.retrieval import RetrievalService
from supportops.storage.chroma_store import ChromaVectorStore
from supportops.storage.models import SearchHit
from supportops.storage.protocols import VectorSearchStore


@pytest.fixture
def mock_provider() -> Mock:
    provider = Mock(spec_set=EmbeddingProvider)

    provider.model = "test-embedding-model"
    provider.dimensions = 3
    provider.embed_text.return_value = [1.0, 0.0, 0.0]

    return provider


@pytest.fixture
def mock_store() -> Mock:
    store = Mock(spec_set=VectorSearchStore)

    store.embedding_model = "test-embedding-model"
    store.dimensions = 3
    store.query.return_value = []

    return store


def make_service(
    provider: Mock,
    store: Mock,
) -> RetrievalService:
    return RetrievalService(
        provider=cast(EmbeddingProvider, provider),
        store=cast(VectorSearchStore, store),
    )


@pytest.fixture
def service(
    mock_provider: Mock,
    mock_store: Mock,
) -> RetrievalService:
    return make_service(mock_provider, mock_store)


def make_chunk(
    document_id: str,
    content: str,
) -> Chunk:
    return Chunk(
        chunk_id=f"{document_id}::0",
        document_id=document_id,
        title=content,
        category=document_id.split("/", 1)[0],
        file_type="md",
        source=document_id,
        content=content,
        chunk_index=0,
        start_char=0,
        end_char=len(content),
    )


def test_compatible_dependencies(
    service: RetrievalService,
    mock_provider: Mock,
    mock_store: Mock,
) -> None:
    assert isinstance(service, RetrievalService)

    mock_provider.embed_text.assert_not_called()
    mock_store.query.assert_not_called()


@pytest.mark.parametrize(
    ("attribute", "value"),
    [
        ("embedding_model", "incompatible-model"),
        ("dimensions", 1536),
    ],
)
def test_incompatible_dependencies(
    mock_provider: Mock,
    mock_store: Mock,
    attribute: str,
    value: str | int,
) -> None:
    setattr(mock_store, attribute, value)

    with pytest.raises(ValueError):
        make_service(mock_provider, mock_store)

    mock_provider.embed_text.assert_not_called()
    mock_store.query.assert_not_called()


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        None,
        123,
        "a" * 2001,
    ],
)
def test_invalid_query(
    service: RetrievalService,
    mock_provider: Mock,
    mock_store: Mock,
    query: object,
) -> None:
    with pytest.raises(ValueError):
        service.retrieve(cast(str, query))

    mock_provider.embed_text.assert_not_called()
    mock_store.query.assert_not_called()


@pytest.mark.parametrize("length", [1, 2000])
def test_valid_query_length(
    service: RetrievalService,
    mock_provider: Mock,
    length: int,
) -> None:
    query = "a" * length

    service.retrieve(f"  {query}  ")

    mock_provider.embed_text.assert_called_once_with(query)


@pytest.mark.parametrize(
    "top_k",
    [
        0,
        -1,
        21,
        True,
        1.5,
        "5",
    ],
)
def test_invalid_top_k(
    service: RetrievalService,
    mock_provider: Mock,
    mock_store: Mock,
    top_k: object,
) -> None:
    with pytest.raises(ValueError):
        service.retrieve(
            query="Password reset",
            top_k=cast(int, top_k),
        )

    mock_provider.embed_text.assert_not_called()
    mock_store.query.assert_not_called()


@pytest.mark.parametrize("top_k", [1, 20])
def test_valid_top_k_boundaries(
    service: RetrievalService,
    mock_store: Mock,
    top_k: int,
) -> None:
    service.retrieve(
        query="Password reset",
        top_k=top_k,
    )

    mock_store.query.assert_called_once_with(
        embedding=[1.0, 0.0, 0.0],
        top_k=top_k,
        category=None,
    )


@pytest.mark.parametrize(
    "category",
    [
        "",
        "   ",
        123,
        True,
    ],
)
def test_invalid_category(
    service: RetrievalService,
    mock_provider: Mock,
    mock_store: Mock,
    category: object,
) -> None:
    with pytest.raises(ValueError):
        service.retrieve(
            query="Password reset",
            category=cast(str, category),
        )

    mock_provider.embed_text.assert_not_called()
    mock_store.query.assert_not_called()


def test_default_retrieval_preserves_results(
    service: RetrievalService,
    mock_provider: Mock,
    mock_store: Mock,
) -> None:
    hits = [
        SearchHit(
            chunk=make_chunk(
                "account/password_reset.md",
                "Password reset",
            ),
            distance=0.2,
        ),
        SearchHit(
            chunk=make_chunk(
                "account/two_factor_auth.md",
                "Two-factor authentication",
            ),
            distance=0.1,
        ),
    ]

    mock_store.query.return_value = hits

    result = service.retrieve("Password reset")

    assert result == hits

    mock_provider.embed_text.assert_called_once_with("Password reset")

    mock_provider.embed_texts.assert_not_called()

    mock_store.query.assert_called_once_with(
        embedding=[1.0, 0.0, 0.0],
        top_k=5,
        category=None,
    )


def test_normalize_and_forward_arguments(
    service: RetrievalService,
    mock_provider: Mock,
    mock_store: Mock,
) -> None:
    service.retrieve(
        query="  How can I reset my password?  ",
        top_k=3,
        category="  account  ",
    )

    mock_provider.embed_text.assert_called_once_with("How can I reset my password?")

    mock_store.query.assert_called_once_with(
        embedding=[1.0, 0.0, 0.0],
        top_k=3,
        category="account",
    )


def test_empty_search_result(
    service: RetrievalService,
    mock_provider: Mock,
    mock_store: Mock,
) -> None:
    mock_store.query.return_value = []

    result = service.retrieve("Unknown information")

    assert result == []

    mock_provider.embed_text.assert_called_once()
    mock_store.query.assert_called_once()


@pytest.mark.parametrize(
    "error_type",
    [
        EmbeddingRequestError,
        EmbeddingResponseError,
    ],
)
def test_embedding_error_is_wrapped(
    service: RetrievalService,
    mock_provider: Mock,
    mock_store: Mock,
    error_type: type[EmbeddingError],
) -> None:
    original_error = error_type("Test embedding failure")

    mock_provider.embed_text.side_effect = original_error

    with pytest.raises(
        RetrievalError,
        match="embedding generation",
    ) as exc_info:
        service.retrieve("Password reset")

    assert exc_info.value.__cause__ is original_error

    mock_provider.embed_text.assert_called_once()
    mock_store.query.assert_not_called()


def test_provider_value_error_is_preserved(
    service: RetrievalService,
    mock_provider: Mock,
    mock_store: Mock,
) -> None:
    original_error = ValueError("Token limit exceeded")

    mock_provider.embed_text.side_effect = original_error

    with pytest.raises(ValueError) as exc_info:
        service.retrieve("Password reset")

    assert exc_info.value is original_error

    mock_store.query.assert_not_called()


@pytest.mark.parametrize(
    "original_error",
    [
        RuntimeError("Database unavailable"),
        ValueError("Invalid stored embedding"),
    ],
)
def test_vector_search_error_is_wrapped(
    service: RetrievalService,
    mock_provider: Mock,
    mock_store: Mock,
    original_error: Exception,
) -> None:
    mock_store.query.side_effect = original_error

    with pytest.raises(
        RetrievalError,
        match="Vector search failed",
    ) as exc_info:
        service.retrieve("Password reset")

    assert exc_info.value.__cause__ is original_error

    mock_provider.embed_text.assert_called_once()
    mock_store.query.assert_called_once()


class FakeEmbeddingProvider:
    @property
    def model(self) -> str:
        return "test-embedding-model"

    @property
    def dimensions(self) -> int:
        return 3

    def embed_text(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Text cannot be empty")

        return [1.0, 0.0, 0.0]

    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        return [self.embed_text(text) for text in texts]


@pytest.fixture
def chroma_store() -> ChromaVectorStore:
    return ChromaVectorStore(
        client=chromadb.EphemeralClient(),
        embedding_model="test-embedding-model",
        dimensions=3,
        collection_name=f"test_{uuid4().hex}",
    )


@pytest.fixture
def seeded_service(
    chroma_store: ChromaVectorStore,
) -> RetrievalService:
    chunks = [
        make_chunk(
            "account/password_reset.md",
            "Password reset",
        ),
        make_chunk(
            "account/two_factor_auth.md",
            "Two-factor authentication",
        ),
        make_chunk(
            "billing/refund_policy.md",
            "Refund policy",
        ),
        make_chunk(
            "troubleshooting/api_errors.md",
            "API errors",
        ),
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.8, 0.2, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]

    chroma_store.upsert(
        chunks=chunks,
        embeddings=embeddings,
    )

    return RetrievalService(
        provider=FakeEmbeddingProvider(),
        store=chroma_store,
    )


def test_retrieval_with_real_chroma(
    seeded_service: RetrievalService,
) -> None:
    hits = seeded_service.retrieve(
        query="How can I reset my password?",
        top_k=2,
    )

    assert len(hits) == 2

    assert hits[0].chunk.document_id == ("account/password_reset.md")

    assert hits[1].chunk.document_id == ("account/two_factor_auth.md")

    assert hits[0].chunk.content == "Password reset"
    assert hits[0].chunk.category == "account"

    assert hits[0].distance == pytest.approx(
        0.0,
        abs=1e-6,
    )

    assert hits[0].distance < hits[1].distance


def test_retrieval_with_category_filter(
    seeded_service: RetrievalService,
) -> None:
    hits = seeded_service.retrieve(
        query="Password reset",
        top_k=5,
        category="billing",
    )

    assert len(hits) == 1

    assert hits[0].chunk.document_id == ("billing/refund_policy.md")

    assert hits[0].chunk.category == "billing"


def test_top_k_exceeds_available_records(
    seeded_service: RetrievalService,
) -> None:
    hits = seeded_service.retrieve(
        query="Password reset",
        top_k=20,
    )

    assert len(hits) == 4

    assert {hit.chunk.document_id for hit in hits} == {
        "account/password_reset.md",
        "account/two_factor_auth.md",
        "billing/refund_policy.md",
        "troubleshooting/api_errors.md",
    }


def test_retrieval_from_empty_collection(
    chroma_store: ChromaVectorStore,
) -> None:
    service = RetrievalService(
        provider=FakeEmbeddingProvider(),
        store=chroma_store,
    )

    result = service.retrieve(
        query="Password reset",
    )

    assert result == []


def test_retrieval_without_category_matches(
    seeded_service: RetrievalService,
) -> None:
    result = seeded_service.retrieve(
        query="Password reset",
        category="nonexistent",
    )

    assert result == []


def test_forwards_provider_embedding(
    service: RetrievalService,
    mock_provider: Mock,
    mock_store: Mock,
) -> None:
    embedding = [0.2, 0.3, 0.4]

    mock_provider.embed_text.return_value = embedding

    service.retrieve("Password reset")

    mock_store.query.assert_called_once_with(
        embedding=embedding,
        top_k=5,
        category=None,
    )
