from collections.abc import Sequence
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import chromadb
import pytest
from chromadb.api import ClientAPI
from pydantic import ValidationError

from supportops.ingestion.models import Chunk
from supportops.storage.chroma_store import ChromaVectorStore
from supportops.storage.models import SearchHit


@pytest.fixture
def client() -> ClientAPI:
    return chromadb.EphemeralClient()


@pytest.fixture
def collection_name() -> str:
    return f"test_{uuid4().hex}"


@pytest.fixture
def store(
    client: ClientAPI,
    collection_name: str,
) -> ChromaVectorStore:
    return ChromaVectorStore(
        client=client,
        embedding_model="test-embedding-model",
        dimensions=3,
        collection_name=collection_name,
    )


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
        make_chunk(
            index=0,
            content="Refund policy",
        ),
        make_chunk(
            index=1,
            content="Refund processing time",
        ),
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
        [0.9, 0.1, 0.0],
        [0.0, 1.0, 0.0],
    ]


def test_create_collection(
    store: ChromaVectorStore,
    client: ClientAPI,
    collection_name: str,
) -> None:
    collection = client.get_collection(
        name=collection_name,
        embedding_function=None,
    )

    assert store.count() == 0
    assert collection.metadata is not None
    assert collection.metadata["embedding_model"] == ("test-embedding-model")
    assert collection.metadata["dimensions"] == 3

    hnsw = collection.configuration.get("hnsw")

    assert hnsw is not None
    assert hnsw.get("space") == "cosine"


def test_reopen_collection(
    store: ChromaVectorStore,
    client: ClientAPI,
    collection_name: str,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    store.upsert(chunks, embeddings)

    reopened = ChromaVectorStore(
        client=client,
        embedding_model="test-embedding-model",
        dimensions=3,
        collection_name=collection_name,
    )

    assert reopened.count() == 3


@pytest.mark.parametrize(
    ("model", "dimensions"),
    [
        ("another-model", 3),
        ("test-embedding-model", 4),
    ],
)
def test_incompatible_configuration(
    store: ChromaVectorStore,
    client: ClientAPI,
    collection_name: str,
    model: str,
    dimensions: int,
) -> None:
    with pytest.raises(ValueError):
        ChromaVectorStore(
            client=client,
            embedding_model=model,
            dimensions=dimensions,
            collection_name=collection_name,
        )

    assert store.count() == 0


def test_incompatible_distance_metric(
    client: ClientAPI,
    collection_name: str,
) -> None:
    client.create_collection(
        name=collection_name,
        embedding_function=None,
        metadata={
            "embedding_model": "test-embedding-model",
            "dimensions": 3,
        },
        configuration={
            "hnsw": {"space": "l2"},
        },
    )

    with pytest.raises(ValueError):
        ChromaVectorStore(
            client=client,
            embedding_model="test-embedding-model",
            dimensions=3,
            collection_name=collection_name,
        )


@pytest.mark.parametrize(
    "dimensions",
    [0, -1, True],
)
def test_invalid_dimensions(
    client: ClientAPI,
    collection_name: str,
    dimensions: int,
) -> None:
    with pytest.raises(ValueError):
        ChromaVectorStore(
            client=client,
            embedding_model="test-embedding-model",
            dimensions=dimensions,
            collection_name=collection_name,
        )


@pytest.mark.parametrize("model", ["", "   "])
def test_invalid_model(
    client: ClientAPI,
    collection_name: str,
    model: str,
) -> None:
    with pytest.raises(ValueError):
        ChromaVectorStore(
            client=client,
            embedding_model=model,
            dimensions=3,
            collection_name=collection_name,
        )


def test_missing_collection_metadata(
    client: ClientAPI,
    collection_name: str,
) -> None:
    client.create_collection(
        name=collection_name,
        embedding_function=None,
        configuration={
            "hnsw": {"space": "cosine"},
        },
    )

    with pytest.raises(ValueError):
        ChromaVectorStore(
            client=client,
            embedding_model="test-embedding-model",
            dimensions=3,
            collection_name=collection_name,
        )


def test_persistent_storage(
    tmp_path: Path,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    path = str(tmp_path / "chroma")

    client = chromadb.PersistentClient(path=path)

    store = ChromaVectorStore(
        client=client,
        embedding_model="test-embedding-model",
        dimensions=3,
    )

    store.upsert(chunks, embeddings)

    reopened_client = chromadb.PersistentClient(
        path=path,
    )

    reopened_store = ChromaVectorStore(
        client=reopened_client,
        embedding_model="test-embedding-model",
        dimensions=3,
    )

    assert reopened_store.count() == 3

    hits = reopened_store.query(
        [1.0, 0.0, 0.0],
        top_k=1,
    )

    assert hits[0].chunk == chunks[0]


def test_upsert_chunks(
    store: ChromaVectorStore,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    store.upsert(chunks, embeddings)

    assert store.count() == 3


def test_metadata_preservation(
    store: ChromaVectorStore,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    store.upsert(chunks, embeddings)

    hits = store.query(
        [1.0, 0.0, 0.0],
        top_k=1,
    )

    assert hits[0].chunk == chunks[0]


def test_idempotent_upsert(
    store: ChromaVectorStore,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    store.upsert(chunks, embeddings)
    store.upsert(chunks, embeddings)

    assert store.count() == 3


def test_upsert_updates_existing_chunk(
    store: ChromaVectorStore,
) -> None:
    original = make_chunk(
        content="Original refund policy",
    )

    updated = make_chunk(
        content="Updated refund policy",
    )

    store.upsert(
        [original],
        [[1.0, 0.0, 0.0]],
    )

    store.upsert(
        [updated],
        [[0.0, 1.0, 0.0]],
    )

    assert store.count() == 1

    hits = store.query(
        [0.0, 1.0, 0.0],
        top_k=1,
    )

    assert hits[0].chunk == updated
    assert hits[0].distance == pytest.approx(
        0.0,
        abs=1e-6,
    )


def test_empty_upsert(
    store: ChromaVectorStore,
) -> None:
    store.upsert([], [])

    assert store.count() == 0


def test_mismatched_input_lengths(
    store: ChromaVectorStore,
    chunks: list[Chunk],
) -> None:
    with pytest.raises(ValueError):
        store.upsert(chunks, [])

    with pytest.raises(ValueError):
        store.upsert([], [[1.0, 0.0, 0.0]])

    assert store.count() == 0


def test_duplicate_chunk_ids(
    store: ChromaVectorStore,
) -> None:
    chunk = make_chunk()

    with pytest.raises(ValueError):
        store.upsert(
            [chunk, chunk],
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
        )

    assert store.count() == 0


@pytest.mark.parametrize(
    "embedding",
    [
        [],
        [1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [float("nan"), 0.0, 1.0],
        [float("inf"), 0.0, 1.0],
        [float("-inf"), 0.0, 1.0],
        [0.0, 0.0, 0.0],
    ],
)
def test_invalid_upsert_embedding(
    store: ChromaVectorStore,
    embedding: list[float],
) -> None:
    with pytest.raises(ValueError):
        store.upsert(
            [make_chunk()],
            [embedding],
        )

    assert store.count() == 0


def test_validate_all_before_upsert(
    store: ChromaVectorStore,
    chunks: list[Chunk],
) -> None:
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
    ]

    with pytest.raises(ValueError):
        store.upsert(chunks, embeddings)

    assert store.count() == 0


def test_query_ranking(
    store: ChromaVectorStore,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    store.upsert(chunks, embeddings)

    hits = store.query(
        [1.0, 0.0, 0.0],
        top_k=3,
    )

    assert [hit.chunk for hit in hits] == chunks

    assert [hit.distance for hit in hits] == pytest.approx(
        [0.0, 0.006116265, 1.0],
        abs=1e-6,
    )


def test_category_filter(
    store: ChromaVectorStore,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    store.upsert(chunks, embeddings)

    hits = store.query(
        [1.0, 0.0, 0.0],
        top_k=3,
        category="account",
    )

    assert len(hits) == 1
    assert hits[0].chunk == chunks[2]
    assert hits[0].chunk.category == "account"


def test_query_empty_collection(
    store: ChromaVectorStore,
) -> None:
    assert store.query([1.0, 0.0, 0.0]) == []


def test_top_k_exceeds_collection_size(
    store: ChromaVectorStore,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    store.upsert(chunks, embeddings)

    hits = store.query(
        [1.0, 0.0, 0.0],
        top_k=100,
    )

    assert len(hits) == 3


def test_filter_without_matches(
    store: ChromaVectorStore,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    store.upsert(chunks, embeddings)

    hits = store.query(
        [1.0, 0.0, 0.0],
        category="nonexistent",
    )

    assert hits == []


@pytest.mark.parametrize(
    "embedding",
    [
        [],
        [1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [float("nan"), 0.0, 1.0],
        [float("inf"), 0.0, 1.0],
        [float("-inf"), 0.0, 1.0],
        [0.0, 0.0, 0.0],
    ],
)
def test_invalid_query_embedding(
    store: ChromaVectorStore,
    embedding: list[float],
) -> None:
    with pytest.raises(ValueError):
        store.query(embedding)


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True],
)
def test_invalid_top_k(
    store: ChromaVectorStore,
    top_k: int,
) -> None:
    with pytest.raises(ValueError):
        store.query(
            [1.0, 0.0, 0.0],
            top_k=top_k,
        )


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

    with pytest.raises(ValueError):
        store.query(
            [1.0, 0.0, 0.0],
            top_k=1,
        )


def test_get_chunk_ids(
    store: ChromaVectorStore,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    store.upsert(chunks, embeddings)

    ids = store.get_chunk_ids(
        "billing/refund.md",
    )

    assert set(ids) == {
        chunks[0].chunk_id,
        chunks[1].chunk_id,
    }


def test_get_nonexistent_document_ids(
    store: ChromaVectorStore,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    store.upsert(chunks, embeddings)

    assert store.get_chunk_ids("nonexistent.md") == []


def test_delete_selected_chunks(
    store: ChromaVectorStore,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    store.upsert(chunks, embeddings)

    store.delete_chunks(
        [chunks[0].chunk_id],
    )

    assert store.count() == 2

    assert store.get_chunk_ids(
        chunks[0].document_id,
    ) == [chunks[1].chunk_id]


def test_delete_preserves_other_documents(
    store: ChromaVectorStore,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    store.upsert(chunks, embeddings)

    ids = store.get_chunk_ids(
        "billing/refund.md",
    )

    store.delete_chunks(ids)

    assert store.count() == 1

    hits = store.query(
        [0.0, 1.0, 0.0],
    )

    assert len(hits) == 1
    assert hits[0].chunk == chunks[2]


def test_empty_delete(
    store: ChromaVectorStore,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    store.upsert(chunks, embeddings)

    store.delete_chunks([])

    assert store.count() == 3


def test_search_hit_model() -> None:
    chunk = make_chunk()

    hit = SearchHit(
        chunk=chunk,
        distance=0.125,
    )

    assert hit.chunk == chunk
    assert hit.distance == 0.125


@pytest.mark.parametrize(
    "distance",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_search_hit_distance(
    distance: float,
) -> None:
    with pytest.raises(ValidationError):
        SearchHit(
            chunk=make_chunk(),
            distance=distance,
        )


def test_storage_properties(
    store: ChromaVectorStore,
) -> None:
    assert store.embedding_model == "test-embedding-model"
    assert store.dimensions == 3


@pytest.fixture
def batched_store(
    client: ClientAPI,
    collection_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> ChromaVectorStore:
    monkeypatch.setattr(
        client,
        "get_max_batch_size",
        Mock(return_value=2),
    )

    return ChromaVectorStore(
        client=client,
        embedding_model="test-embedding-model",
        dimensions=3,
        collection_name=collection_name,
    )


def test_storage_upsert_batching(
    batched_store: ChromaVectorStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [make_chunk(index=index) for index in range(5)]

    embeddings = [[1.0, 0.0, 0.0] for _ in chunks]

    spy = Mock(wraps=batched_store._collection.upsert)

    monkeypatch.setattr(
        batched_store._collection,
        "upsert",
        spy,
    )

    batched_store.upsert(chunks, embeddings)

    assert batched_store.count() == 5
    assert spy.call_count == 3

    assert [len(call.kwargs["ids"]) for call in spy.call_args_list] == [2, 2, 1]

    assert [chunk_id for call in spy.call_args_list for chunk_id in call.kwargs["ids"]] == [
        chunk.chunk_id for chunk in chunks
    ]


def test_storage_delete_batching(
    batched_store: ChromaVectorStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [make_chunk(index=index) for index in range(5)]

    batched_store.upsert(
        chunks,
        [[1.0, 0.0, 0.0] for _ in chunks],
    )

    spy = Mock(wraps=batched_store._collection.delete)

    monkeypatch.setattr(
        batched_store._collection,
        "delete",
        spy,
    )

    batched_store.delete_chunks([chunk.chunk_id for chunk in chunks])

    assert batched_store.count() == 0
    assert spy.call_count == 3

    assert [len(call.kwargs["ids"]) for call in spy.call_args_list] == [2, 2, 1]


def test_validate_before_first_storage_batch(
    batched_store: ChromaVectorStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [make_chunk(index=index) for index in range(3)]

    embeddings = [
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]

    spy = Mock(wraps=batched_store._collection.upsert)

    monkeypatch.setattr(
        batched_store._collection,
        "upsert",
        spy,
    )

    with pytest.raises(ValueError):
        batched_store.upsert(chunks, embeddings)

    spy.assert_not_called()
    assert batched_store.count() == 0
