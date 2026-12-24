from collections.abc import Sequence
from typing import cast
from unittest.mock import Mock
from uuid import uuid4

import chromadb
import pytest
from chromadb.api import ClientAPI
from pydantic import ValidationError

from supportops.ingestion.models import Chunk
from supportops.storage.chroma_store import ChromaVectorStore
from supportops.storage.models import SearchHit

MODEL = "test-embedding-model"
DIMENSIONS = 3


@pytest.fixture
def client() -> ClientAPI:
    return chromadb.EphemeralClient()


@pytest.fixture
def collection_name() -> str:
    return f"test_{uuid4().hex}"


def make_store(
    client: ClientAPI,
    name: str,
    model: str = MODEL,
    dimensions: int = DIMENSIONS,
) -> ChromaVectorStore:
    return ChromaVectorStore(
        client=client,
        embedding_model=model,
        dimensions=dimensions,
        collection_name=name,
    )


@pytest.fixture
def store(client: ClientAPI, collection_name: str) -> ChromaVectorStore:
    return make_store(client, collection_name)


def make_chunk(
    document_id: str = "billing/refund.md",
    index: int = 0,
    content: str = "Refund policy",
    category: str = "billing",
) -> Chunk:
    start = index * 100

    return Chunk(
        chunk_id=f"{document_id}::{index}",
        document_id=document_id,
        title="Test document",
        source=document_id,
        category=category,
        file_type="md",
        content=content,
        chunk_index=index,
        start_char=start,
        end_char=start + len(content),
    )


@pytest.fixture
def chunks() -> list[Chunk]:
    return [
        make_chunk(),
        make_chunk(index=1, content="Refund processing time"),
        make_chunk(
            document_id="account/password.md",
            content="Password reset",
            category="account",
        ),
    ]


@pytest.fixture
def embeddings() -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0],
        [3.0, 4.0, 0.0],
        [0.0, 1.0, 0.0],
    ]


@pytest.fixture
def populated_store(
    store: ChromaVectorStore,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> ChromaVectorStore:
    store.upsert(chunks, embeddings)
    return store


# Collection configuration


def test_idempotent_upsert_and_reopen(
    populated_store: ChromaVectorStore,
    client: ClientAPI,
    collection_name: str,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    populated_store.upsert(chunks, embeddings)

    reopened = make_store(client, collection_name)

    assert reopened.count() == len(chunks)
    assert reopened.embedding_model == MODEL
    assert reopened.dimensions == DIMENSIONS

    hits = reopened.query(embeddings[0], top_k=1)

    assert len(hits) == 1
    assert hits[0].chunk == chunks[0]


@pytest.mark.parametrize(
    "model,dimensions",
    [
        ("another-model", DIMENSIONS),
        (MODEL, DIMENSIONS + 1),
    ],
    ids=["model-mismatch", "dimension-mismatch"],
)
def test_incompatible_collection_preserves_data(
    populated_store: ChromaVectorStore,
    client: ClientAPI,
    collection_name: str,
    model: str,
    dimensions: int,
) -> None:
    with pytest.raises(ValueError):
        make_store(client, collection_name, model, dimensions)

    assert populated_store.count() == 3


def test_incompatible_distance_metric(
    client: ClientAPI,
    collection_name: str,
) -> None:
    client.create_collection(
        name=collection_name,
        embedding_function=None,
        metadata={"embedding_model": MODEL, "dimensions": DIMENSIONS},
        configuration={"hnsw": {"space": "l2"}},
    )

    with pytest.raises(ValueError):
        make_store(client, collection_name)


def test_missing_collection_metadata(
    client: ClientAPI,
    collection_name: str,
) -> None:
    client.create_collection(
        name=collection_name,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )

    with pytest.raises(ValueError):
        make_store(client, collection_name)


@pytest.mark.parametrize(
    "model,dimensions",
    [
        ("   ", DIMENSIONS),
        (MODEL, 0),
        (MODEL, True),
    ],
    ids=["blank-model", "zero-dimensions", "boolean-dimensions"],
)
def test_invalid_configuration(
    client: ClientAPI,
    collection_name: str,
    model: str,
    dimensions: int,
) -> None:
    with pytest.raises(ValueError):
        make_store(client, collection_name, model, dimensions)


# Storage operations


def test_empty_store_operations(store: ChromaVectorStore) -> None:
    store.upsert([], [])

    assert store.count() == 0
    assert store.query([1.0, 0.0, 0.0]) == []


def test_upsert_updates_existing_chunk(store: ChromaVectorStore) -> None:
    original = make_chunk(content="Original policy")
    updated = make_chunk(content="Updated policy")

    store.upsert([original], [[1.0, 0.0, 0.0]])
    store.upsert([updated], [[0.0, 1.0, 0.0]])

    hits = store.query([0.0, 1.0, 0.0], top_k=1)

    assert store.count() == 1
    assert hits[0].chunk == updated
    assert hits[0].distance == pytest.approx(0.0, abs=1e-6)


def test_mismatched_input_lengths(store: ChromaVectorStore) -> None:
    with pytest.raises(ValueError):
        store.upsert([make_chunk()], [])

    with pytest.raises(ValueError):
        store.upsert([], [[1.0, 0.0, 0.0]])

    assert store.count() == 0


def test_duplicate_chunk_ids(store: ChromaVectorStore) -> None:
    chunk = make_chunk()

    with pytest.raises(ValueError):
        store.upsert(
            [chunk, chunk],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        )

    assert store.count() == 0


@pytest.mark.parametrize(
    "embedding",
    [
        [1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [float("nan"), 0.0, 1.0],
        [float("inf"), 0.0, 1.0],
        [0.0, 0.0, 0.0],
    ],
    ids=["short", "long", "nan", "infinity", "zero-vector"],
)
def test_invalid_embedding_prevents_partial_upsert(
    store: ChromaVectorStore,
    chunks: list[Chunk],
    embeddings: list[list[float]],
    embedding: list[float],
) -> None:
    embeddings[-1] = embedding

    with pytest.raises(ValueError):
        store.upsert(chunks, embeddings)

    assert store.count() == 0


# Search


def test_query_ranking_and_metadata(
    populated_store: ChromaVectorStore,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    hits = populated_store.query(embeddings[0], top_k=100)

    assert [hit.chunk for hit in hits] == chunks
    assert [hit.distance for hit in hits] == pytest.approx(
        [0.0, 0.4, 1.0],
        abs=1e-6,
    )


@pytest.mark.parametrize(
    "category,expected_ids",
    [
        ("account", ["account/password.md::0"]),
        ("nonexistent", []),
    ],
)
def test_category_filter(
    populated_store: ChromaVectorStore,
    category: str,
    expected_ids: list[str],
) -> None:
    hits = populated_store.query(
        [1.0, 0.0, 0.0],
        category=category,
    )

    assert [hit.chunk.chunk_id for hit in hits] == expected_ids


@pytest.mark.parametrize(
    "embedding",
    [[1.0, 0.0], [0.0, 0.0, 0.0]],
    ids=["wrong-dimensions", "zero-vector"],
)
def test_invalid_query_embedding(
    store: ChromaVectorStore,
    embedding: list[float],
) -> None:
    with pytest.raises(ValueError):
        store.query(embedding)


@pytest.mark.parametrize("top_k", [0, True])
def test_invalid_top_k(store: ChromaVectorStore, top_k: int) -> None:
    with pytest.raises(ValueError):
        store.query([1.0, 0.0, 0.0], top_k=top_k)


def test_corrupted_stored_chunk(
    store: ChromaVectorStore,
    client: ClientAPI,
    collection_name: str,
) -> None:
    collection = client.get_collection(
        name=collection_name,
        embedding_function=None,
    )

    embeddings: list[Sequence[float] | Sequence[int]] = [[1.0, 0.0, 0.0]]

    collection.upsert(
        ids=["broken-chunk"],
        documents=["Broken document"],
        embeddings=embeddings,
        metadatas=[{"category": "billing"}],
    )

    with pytest.raises(ValidationError):
        store.query([1.0, 0.0, 0.0])


# Deletion


def test_selective_deletion_preserves_other_documents(
    populated_store: ChromaVectorStore,
    chunks: list[Chunk],
) -> None:
    store = populated_store
    document_id = chunks[0].document_id

    assert set(store.get_chunk_ids(document_id)) == {
        chunks[0].chunk_id,
        chunks[1].chunk_id,
    }

    assert store.get_chunk_ids("missing.md") == []

    store.delete_chunks([])
    assert store.count() == 3

    store.delete_chunks([chunks[0].chunk_id])

    assert store.count() == 2
    assert store.get_chunk_ids(document_id) == [chunks[1].chunk_id]

    store.delete_chunks(store.get_chunk_ids(document_id))

    assert store.count() == 1
    assert store.get_chunk_ids(document_id) == []

    hits = store.query([0.0, 1.0, 0.0])

    assert [hit.chunk for hit in hits] == [chunks[2]]


# Search result validation


@pytest.mark.parametrize("distance", [float("nan"), float("inf")])
def test_search_hit_rejects_nonfinite_distance(distance: float) -> None:
    with pytest.raises(ValidationError):
        SearchHit(chunk=make_chunk(), distance=distance)


# Batch processing


def test_storage_batching_and_prevalidation() -> None:
    client = Mock(spec=ClientAPI)
    client.get_max_batch_size.return_value = 2

    collection = client.get_or_create_collection.return_value
    collection.metadata = {
        "embedding_model": MODEL,
        "dimensions": DIMENSIONS,
    }
    collection.configuration = {"hnsw": {"space": "cosine"}}

    store = make_store(cast(ClientAPI, client), "test_batch")

    chunks = [make_chunk(index=i) for i in range(5)]
    embeddings = [[1.0, 0.0, 0.0] for _ in chunks]
    ids = [chunk.chunk_id for chunk in chunks]

    invalid = [*embeddings[:-1], [0.0, 0.0, 0.0]]

    with pytest.raises(ValueError):
        store.upsert(chunks, invalid)

    collection.upsert.assert_not_called()

    store.upsert(chunks, embeddings)
    store.delete_chunks(ids)

    expected_batches = [ids[:2], ids[2:4], ids[4:]]

    for operation in (collection.upsert, collection.delete):
        assert [
            call.kwargs["ids"]
            for call in operation.call_args_list
        ] == expected_batches