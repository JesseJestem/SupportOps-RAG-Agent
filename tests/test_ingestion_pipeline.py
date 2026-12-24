from pathlib import Path
from unittest.mock import DEFAULT, patch
from uuid import uuid4

import chromadb
import pytest
from pydantic import ValidationError

from supportops.embeddings.exceptions import EmbeddingRequestError
from supportops.ingestion import pipeline as pipeline_module
from supportops.ingestion.exceptions import IngestionError
from supportops.ingestion.loader import load_documents
from supportops.ingestion.models import IngestionConfig, IngestionResult
from supportops.ingestion.pipeline import IngestionPipeline
from supportops.storage.chroma_store import ChromaVectorStore

CHUNK_SIZE = 12
DOCUMENT_ID = "refund.md"


class FakeEmbeddingProvider:
    @property
    def model(self) -> str:
        return "text-embedding-3-small"

    @property
    def dimensions(self) -> int:
        return 3

    def embed_text(self, text: str) -> list[float]:
        return [
            1.0,
            float(len(text)),
            float(sum(map(ord, text)) % 101),
        ]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_text(text) for text in texts]


@pytest.fixture
def provider() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider()


@pytest.fixture
def config() -> IngestionConfig:
    return IngestionConfig(
        max_tokens=256,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=0,
    )


@pytest.fixture
def store(provider: FakeEmbeddingProvider) -> ChromaVectorStore:
    return ChromaVectorStore(
        client=chromadb.EphemeralClient(),
        embedding_model=provider.model,
        dimensions=provider.dimensions,
        collection_name=f"test_{uuid4().hex}",
    )


@pytest.fixture
def pipeline(
    provider: FakeEmbeddingProvider,
    store: ChromaVectorStore,
    config: IngestionConfig,
) -> IngestionPipeline:
    return IngestionPipeline(provider=provider, store=store, config=config)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    directory = tmp_path / "knowledge_base"
    directory.mkdir()
    return directory


def write_document(root: Path, relative_path: str, content: str) -> Path:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def make_content(letters: str) -> str:
    return "".join(letter * CHUNK_SIZE for letter in letters)


def expected_chunks(letters: str) -> dict[str, str]:
    return {
        f"{DOCUMENT_ID}::{index}": letter * CHUNK_SIZE
        for index, letter in enumerate(letters)
        if letter != "-"
    }


def stored_contents(store: ChromaVectorStore) -> dict[str, str]:
    hits = store.query(
        [1.0, 0.0, 0.0],
        top_k=max(1, store.count()),
    )

    return {hit.chunk.chunk_id: hit.chunk.content for hit in hits}


@pytest.fixture
def shortened_document(
    pipeline: IngestionPipeline,
    root: Path,
) -> Path:
    path = write_document(root, DOCUMENT_ID, make_content("ABC"))
    pipeline.ingest(root)

    path.write_text(make_content("X"), encoding="utf-8")

    return path


# Configuration and validation


@pytest.mark.parametrize(
    "values",
    [
        {"max_tokens": 0},
        {"max_tokens": 8192},
        {"max_tokens": True},
        {"chunk_size": 0},
        {"chunk_overlap": -1},
        {"chunk_size": 100, "chunk_overlap": 100},
    ],
    ids=[
        "zero-budget",
        "excessive-budget",
        "boolean-budget",
        "zero-size",
        "negative-overlap",
        "invalid-overlap",
    ],
)
def test_invalid_ingestion_config(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        IngestionConfig.model_validate(values)


def test_invalid_ingestion_result() -> None:
    with pytest.raises(ValidationError):
        IngestionResult(
            documents_processed=-1,
            chunks_upserted=0,
            stale_chunks_deleted=0,
            total_chunks=0,
        )


@pytest.mark.parametrize(
    "model,dimensions",
    [
        ("another-model", 3),
        ("text-embedding-3-small", 4),
    ],
    ids=["model-mismatch", "dimension-mismatch"],
)
def test_incompatible_provider_and_store(
    provider: FakeEmbeddingProvider,
    config: IngestionConfig,
    model: str,
    dimensions: int,
) -> None:
    store = ChromaVectorStore(
        client=chromadb.EphemeralClient(),
        embedding_model=model,
        dimensions=dimensions,
        collection_name=f"test_{uuid4().hex}",
    )

    with pytest.raises(ValueError):
        IngestionPipeline(provider=provider, store=store, config=config)


def test_duplicate_document_ids(
    pipeline: IngestionPipeline,
    store: ChromaVectorStore,
    root: Path,
) -> None:
    write_document(root, DOCUMENT_ID, "Refund")
    document = load_documents(root)[0]

    with (
        patch.object(
            pipeline_module,
            "load_documents",
            return_value=[document, document],
        ),
        pytest.raises(ValueError),
    ):
        pipeline.ingest(root)


# Successful ingestion


def test_ingestion_is_idempotent(
    pipeline: IngestionPipeline,
    store: ChromaVectorStore,
    provider: FakeEmbeddingProvider,
    root: Path,
) -> None:
    write_document(root, "billing/refund.md", "\n\nRefund cafe\u0301\n\n")
    write_document(root, "account/login.txt", "Login")

    first = pipeline.ingest(root)
    second = pipeline.ingest(root)

    assert (
        first
        == second
        == IngestionResult(
            documents_processed=2,
            chunks_upserted=2,
            stale_chunks_deleted=0,
            total_chunks=2,
        )
    )

    assert store.count() == 2

    hits = store.query(
        provider.embed_text("Refund café"),
        top_k=1,
        category="billing",
    )

    assert len(hits) == 1

    chunk = hits[0].chunk

    assert chunk.content == "Refund café"
    assert chunk.document_id == chunk.source == "billing/refund.md"
    assert chunk.category == "billing"
    assert chunk.start_char == 0
    assert chunk.end_char == len("Refund café")
    assert hits[0].distance == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("new_content", ["X", "XYZ"], ids=["update", "growth"])
def test_document_update(
    pipeline: IngestionPipeline,
    store: ChromaVectorStore,
    root: Path,
    new_content: str,
) -> None:
    path = write_document(root, DOCUMENT_ID, make_content("A"))
    pipeline.ingest(root)

    path.write_text(make_content(new_content), encoding="utf-8")
    result = pipeline.ingest(root)

    assert result.chunks_upserted == len(new_content)
    assert result.stale_chunks_deleted == 0
    assert result.total_chunks == len(new_content)
    assert stored_contents(store) == expected_chunks(new_content)


def test_shrinking_document_preserves_other_documents(
    pipeline: IngestionPipeline,
    store: ChromaVectorStore,
    root: Path,
) -> None:
    first = write_document(root, DOCUMENT_ID, make_content("ABC"))
    second = write_document(root, "login.md", "Login")

    pipeline.ingest(root)

    first.write_text(make_content("X"), encoding="utf-8")
    second.unlink()

    result = pipeline.ingest(root)

    assert result == IngestionResult(
        documents_processed=1,
        chunks_upserted=1,
        stale_chunks_deleted=2,
        total_chunks=2,
    )

    assert stored_contents(store) == {
        **expected_chunks("X"),
        "login.md::0": "Login",
    }


def test_empty_directory_preserves_index(
    pipeline: IngestionPipeline,
    store: ChromaVectorStore,
    root: Path,
) -> None:
    path = write_document(root, DOCUMENT_ID, "Refund")
    pipeline.ingest(root)

    path.unlink()
    result = pipeline.ingest(root)

    assert result == IngestionResult(
        documents_processed=0,
        chunks_upserted=0,
        stale_chunks_deleted=0,
        total_chunks=1,
    )

    assert stored_contents(store) == {"refund.md::0": "Refund"}


def test_missing_directory(
    pipeline: IngestionPipeline,
    root: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        pipeline.ingest(root / "missing")


# Failure handling and recovery


@pytest.mark.parametrize(
    "stage,expected_state",
    [
        ("embedding", "ABC"),
        ("upsert", "ABC"),
        ("delete", "XBC"),
    ],
)
def test_ingestion_failure_and_retry(
    pipeline: IngestionPipeline,
    provider: FakeEmbeddingProvider,
    store: ChromaVectorStore,
    root: Path,
    shortened_document: Path,
    stage: str,
    expected_state: str,
) -> None:
    error: Exception

    if stage == "embedding":
        target: object = provider
        method = "embed_texts"
        error = EmbeddingRequestError("Embedding failure")
    else:
        target = store
        method = "upsert" if stage == "upsert" else "delete_chunks"
        error = RuntimeError("Storage failure")

    with (
        patch.object(target, method, side_effect=error),
        pytest.raises(IngestionError) as exc_info,
    ):
        pipeline.ingest(root)

    assert exc_info.value.__cause__ is error
    assert shortened_document.name in str(exc_info.value)
    assert stored_contents(store) == expected_chunks(expected_state)

    result = pipeline.ingest(root)

    assert result.stale_chunks_deleted == 2
    assert result.total_chunks == 1
    assert stored_contents(store) == expected_chunks("X")


@pytest.mark.parametrize(
    "operation,original,updated,partial,deleted",
    [
        ("upsert", "ABCD", "XYZ", "XYCD", 1),
        ("delete", "ABCDEF", "X", "X--DEF", 3),
    ],
    ids=["partial-upsert", "partial-delete"],
)
def test_recovery_after_partial_storage_failure(
    provider: FakeEmbeddingProvider,
    config: IngestionConfig,
    root: Path,
    operation: str,
    original: str,
    updated: str,
    partial: str,
    deleted: int,
) -> None:
    client = chromadb.EphemeralClient()
    name = f"test_{uuid4().hex}"

    collection = client.create_collection(
        name=name,
        embedding_function=None,
        metadata={
            "embedding_model": provider.model,
            "dimensions": provider.dimensions,
        },
        configuration={"hnsw": {"space": "cosine"}},
    )

    with (
        patch.object(client, "get_max_batch_size", return_value=2),
        patch.object(client, "get_or_create_collection", return_value=collection),
    ):
        store = ChromaVectorStore(
            client=client,
            embedding_model=provider.model,
            dimensions=provider.dimensions,
            collection_name=name,
        )

    pipeline = IngestionPipeline(provider=provider, store=store, config=config)

    path = write_document(root, DOCUMENT_ID, make_content(original))
    pipeline.ingest(root)

    assert stored_contents(store) == expected_chunks(original)

    path.write_text(make_content(updated), encoding="utf-8")

    error = RuntimeError("Second storage batch failed")

    with (
        patch.object(
            collection,
            operation,
            wraps=getattr(collection, operation),
            side_effect=[DEFAULT, error],
        ) as storage_operation,
        pytest.raises(IngestionError) as exc_info,
    ):
        pipeline.ingest(root)

    assert exc_info.value.__cause__ is error
    assert DOCUMENT_ID in str(exc_info.value)
    assert storage_operation.call_count == 2
    assert stored_contents(store) == expected_chunks(partial)

    result = pipeline.ingest(root)

    assert result == IngestionResult(
        documents_processed=1,
        chunks_upserted=len(updated),
        stale_chunks_deleted=deleted,
        total_chunks=len(updated),
    )

    assert stored_contents(store) == expected_chunks(updated)
