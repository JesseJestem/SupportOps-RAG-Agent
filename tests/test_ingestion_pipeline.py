from pathlib import Path
from unittest.mock import DEFAULT, Mock
from uuid import uuid4

import chromadb
import pytest
from pydantic import ValidationError

from supportops.embeddings.exceptions import EmbeddingRequestError
from supportops.ingestion import pipeline as pipeline_module
from supportops.ingestion.exceptions import IngestionError
from supportops.ingestion.loader import load_documents
from supportops.ingestion.models import (
    IngestionConfig,
    IngestionResult,
)
from supportops.ingestion.pipeline import IngestionPipeline
from supportops.storage.chroma_store import ChromaVectorStore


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

    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        return [self.embed_text(text) for text in texts]


@pytest.fixture
def provider() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider()


@pytest.fixture
def store(
    provider: FakeEmbeddingProvider,
) -> ChromaVectorStore:
    return ChromaVectorStore(
        client=chromadb.EphemeralClient(),
        embedding_model=provider.model,
        dimensions=provider.dimensions,
        collection_name=f"test_{uuid4().hex}",
    )


@pytest.fixture
def config() -> IngestionConfig:
    return IngestionConfig(
        max_tokens=256,
        chunk_size=12,
        chunk_overlap=0,
    )


@pytest.fixture
def pipeline(
    provider: FakeEmbeddingProvider,
    store: ChromaVectorStore,
    config: IngestionConfig,
) -> IngestionPipeline:
    return IngestionPipeline(
        provider=provider,
        store=store,
        config=config,
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    directory = tmp_path / "knowledge_base"
    directory.mkdir()
    return directory


def write_document(
    root: Path,
    relative_path: str,
    content: str,
) -> Path:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_default_ingestion_config() -> None:
    config = IngestionConfig()

    assert config.max_tokens == 256
    assert config.chunk_size == 1000
    assert config.chunk_overlap == 100


@pytest.mark.parametrize(
    "values",
    [
        {"max_tokens": 0},
        {"max_tokens": 8192},
        {"max_tokens": True},
        {"max_tokens": "256"},
        {"chunk_size": 0},
        {"chunk_size": 100.5},
        {"chunk_overlap": -1},
        {"chunk_size": 100, "chunk_overlap": 100},
        {"chunk_size": 100, "chunk_overlap": 101},
    ],
)
def test_invalid_ingestion_config(
    values: dict[str, object],
) -> None:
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
    ("model", "dimensions"),
    [
        ("another-model", 3),
        ("text-embedding-3-small", 4),
    ],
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
        IngestionPipeline(
            provider=provider,
            store=store,
            config=config,
        )


def test_duplicate_document_ids(
    pipeline: IngestionPipeline,
    store: ChromaVectorStore,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_document(root, "refund.md", "Refund")

    documents = load_documents(root)

    monkeypatch.setattr(
        pipeline_module,
        "load_documents",
        Mock(return_value=[documents[0], documents[0]]),
    )

    with pytest.raises(ValueError):
        pipeline.ingest(root)

    assert store.count() == 0


def test_first_ingestion(
    pipeline: IngestionPipeline,
    store: ChromaVectorStore,
    root: Path,
) -> None:
    write_document(root, "billing/refund.md", "Refund")
    write_document(root, "account/login.txt", "Login")

    result = pipeline.ingest(root)

    assert result == IngestionResult(
        documents_processed=2,
        chunks_upserted=2,
        stale_chunks_deleted=0,
        total_chunks=2,
    )

    assert store.count() == 2


def test_repeated_ingestion(
    pipeline: IngestionPipeline,
    store: ChromaVectorStore,
    root: Path,
) -> None:
    write_document(root, "refund.md", "Refund")

    first = pipeline.ingest(root)
    second = pipeline.ingest(root)

    assert first == second
    assert store.count() == 1


def test_update_document_content(
    pipeline: IngestionPipeline,
    provider: FakeEmbeddingProvider,
    store: ChromaVectorStore,
    root: Path,
) -> None:
    path = write_document(
        root,
        "refund.md",
        "Old policy",
    )

    pipeline.ingest(root)

    path.write_text("New policy", encoding="utf-8")

    result = pipeline.ingest(root)

    hits = store.query(
        provider.embed_text("New policy"),
        top_k=1,
    )

    assert result.total_chunks == 1
    assert hits[0].chunk.content == "New policy"


def test_document_grows(
    pipeline: IngestionPipeline,
    store: ChromaVectorStore,
    root: Path,
) -> None:
    path = write_document(root, "refund.md", "abc")

    pipeline.ingest(root)

    path.write_text(
        "abcdefghijklmnopqrstuvwxyz",
        encoding="utf-8",
    )

    result = pipeline.ingest(root)

    assert result.chunks_upserted == 3
    assert result.stale_chunks_deleted == 0
    assert store.count() == 3


def test_document_shrinks(
    pipeline: IngestionPipeline,
    store: ChromaVectorStore,
    root: Path,
) -> None:
    path = write_document(
        root,
        "refund.md",
        "abcdefghijklmnopqrstuvwxyz",
    )

    pipeline.ingest(root)

    path.write_text("abc", encoding="utf-8")

    result = pipeline.ingest(root)

    assert result == IngestionResult(
        documents_processed=1,
        chunks_upserted=1,
        stale_chunks_deleted=2,
        total_chunks=1,
    )

    assert store.get_chunk_ids("refund.md") == ["refund.md::0"]


def test_preserve_other_documents(
    pipeline: IngestionPipeline,
    store: ChromaVectorStore,
    root: Path,
) -> None:
    first = write_document(
        root,
        "refund.md",
        "abcdefghijklmnopqrstuvwxyz",
    )
    second = write_document(root, "login.md", "Login")

    pipeline.ingest(root)

    first.write_text("abc", encoding="utf-8")

    # Removed files are not automatically deleted from the index.
    second.unlink()

    result = pipeline.ingest(root)

    assert result.stale_chunks_deleted == 2
    assert store.count() == 2
    assert store.get_chunk_ids("login.md") == ["login.md::0"]


def test_empty_directory_preserves_index(
    pipeline: IngestionPipeline,
    root: Path,
    tmp_path: Path,
) -> None:
    write_document(root, "refund.md", "Refund")
    pipeline.ingest(root)

    empty = tmp_path / "empty"
    empty.mkdir()

    result = pipeline.ingest(empty)

    assert result == IngestionResult(
        documents_processed=0,
        chunks_upserted=0,
        stale_chunks_deleted=0,
        total_chunks=1,
    )


def test_missing_directory(
    pipeline: IngestionPipeline,
    root: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        pipeline.ingest(root / "nonexistent")


def test_ingestion_and_vector_search(
    pipeline: IngestionPipeline,
    provider: FakeEmbeddingProvider,
    store: ChromaVectorStore,
    root: Path,
) -> None:
    write_document(
        root,
        "billing/refund.md",
        "\n\nRefund cafe\u0301\n\n",
    )

    pipeline.ingest(root)

    hits = store.query(
        provider.embed_text("Refund café"),
        top_k=1,
        category="billing",
    )

    assert len(hits) == 1

    chunk = hits[0].chunk

    assert chunk.content == "Refund café"
    assert chunk.document_id == "billing/refund.md"
    assert chunk.source == "billing/refund.md"
    assert chunk.category == "billing"
    assert chunk.start_char == 0
    assert chunk.end_char == len("Refund café")
    assert hits[0].distance == pytest.approx(0.0, abs=1e-6)


def test_embedding_failure_preserves_index(
    pipeline: IngestionPipeline,
    provider: FakeEmbeddingProvider,
    store: ChromaVectorStore,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = write_document(
        root,
        "refund.md",
        "abcdefghijklmnopqrstuvwxyz",
    )

    pipeline.ingest(root)

    old_ids = set(store.get_chunk_ids("refund.md"))

    path.write_text("abc", encoding="utf-8")

    original_error = EmbeddingRequestError("Test API failure")

    monkeypatch.setattr(
        provider,
        "embed_texts",
        Mock(side_effect=original_error),
    )

    with pytest.raises(IngestionError) as exc_info:
        pipeline.ingest(root)

    assert exc_info.value.__cause__ is original_error
    assert "refund.md" in str(exc_info.value)
    assert "Embedding generation" in str(exc_info.value)

    assert set(store.get_chunk_ids("refund.md")) == old_ids
    assert store.count() == 3


def test_upsert_failure_does_not_delete(
    pipeline: IngestionPipeline,
    store: ChromaVectorStore,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = write_document(
        root,
        "refund.md",
        "abcdefghijklmnopqrstuvwxyz",
    )

    pipeline.ingest(root)

    path.write_text("abc", encoding="utf-8")

    original_error = RuntimeError("Test storage failure")

    delete_mock = Mock()

    monkeypatch.setattr(
        store,
        "upsert",
        Mock(side_effect=original_error),
    )
    monkeypatch.setattr(
        store,
        "delete_chunks",
        delete_mock,
    )

    with pytest.raises(IngestionError) as exc_info:
        pipeline.ingest(root)

    assert exc_info.value.__cause__ is original_error
    assert "refund.md" in str(exc_info.value)

    delete_mock.assert_not_called()
    assert store.count() == 3


def test_deletion_failure_is_not_hidden(
    pipeline: IngestionPipeline,
    store: ChromaVectorStore,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = write_document(
        root,
        "refund.md",
        "abcdefghijklmnopqrstuvwxyz",
    )

    pipeline.ingest(root)

    path.write_text("abc", encoding="utf-8")

    original_error = RuntimeError("Test deletion failure")

    monkeypatch.setattr(
        store,
        "delete_chunks",
        Mock(side_effect=original_error),
    )

    with pytest.raises(IngestionError) as exc_info:
        pipeline.ingest(root)

    assert exc_info.value.__cause__ is original_error
    assert "Deletion" in str(exc_info.value)
    assert store.count() == 3


def test_retry_after_failure(
    pipeline: IngestionPipeline,
    provider: FakeEmbeddingProvider,
    store: ChromaVectorStore,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_document(root, "refund.md", "Refund")

    with monkeypatch.context() as patch:
        patch.setattr(
            provider,
            "embed_texts",
            Mock(side_effect=EmbeddingRequestError("Temporary failure")),
        )

        with pytest.raises(IngestionError):
            pipeline.ingest(root)

    assert store.count() == 0

    result = pipeline.ingest(root)

    assert result.documents_processed == 1
    assert result.total_chunks == 1


def get_stored_contents(
    store: ChromaVectorStore,
    document_id: str,
) -> dict[str, str]:
    result = store._collection.get(
        where={"document_id": document_id},
        include=["documents"],
    )

    documents = result["documents"]

    assert documents is not None

    contents: dict[str, str] = {}

    for chunk_id, content in zip(
        result["ids"],
        documents,
        strict=True,
    ):
        assert content is not None
        contents[chunk_id] = content

    return contents


def test_recovery_after_partial_upsert_failure(
    pipeline: IngestionPipeline,
    store: ChromaVectorStore,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = "refund.md"

    old_content = "A" * 12 + "B" * 12 + "C" * 12 + "D" * 12

    new_content = "X" * 12 + "Y" * 12 + "Z" * 12

    path = write_document(
        root,
        document_id,
        old_content,
    )

    # 1. Configure storage batching
    monkeypatch.setattr(store, "_max_batch_size", 2)

    # 2. Initial ingestion
    initial_result = pipeline.ingest(root)

    assert initial_result.total_chunks == 4

    assert get_stored_contents(store, document_id) == {
        "refund.md::0": "A" * 12,
        "refund.md::1": "B" * 12,
        "refund.md::2": "C" * 12,
        "refund.md::3": "D" * 12,
    }

    # 3. Modify and shorten the document
    path.write_text(new_content, encoding="utf-8")

    original_error = RuntimeError("Second upsert batch failed")

    # 4. Inject failure into the second storage batch
    with monkeypatch.context() as patch:
        upsert_spy = Mock(
            wraps=store._collection.upsert,
            side_effect=[DEFAULT, original_error],
        )

        delete_spy = Mock(wraps=store.delete_chunks)

        patch.setattr(
            store._collection,
            "upsert",
            upsert_spy,
        )

        patch.setattr(
            store,
            "delete_chunks",
            delete_spy,
        )

        with pytest.raises(IngestionError) as exc_info:
            pipeline.ingest(root)

        # 5. Verify error propagation
        assert exc_info.value.__cause__ is original_error
        assert "Upsert" in str(exc_info.value)
        assert document_id in str(exc_info.value)

        assert upsert_spy.call_count == 2

        assert upsert_spy.call_args_list[0].kwargs["ids"] == [
            "refund.md::0",
            "refund.md::1",
        ]

        assert upsert_spy.call_args_list[1].kwargs["ids"] == [
            "refund.md::2",
        ]

        delete_spy.assert_not_called()

        # 6. Verify actual partially updated database
        assert store.count() == 4

        assert get_stored_contents(store, document_id) == {
            "refund.md::0": "X" * 12,
            "refund.md::1": "Y" * 12,
            "refund.md::2": "C" * 12,
            "refund.md::3": "D" * 12,
        }

    # 7. Retry with restored storage behavior
    result = pipeline.ingest(root)

    assert result == IngestionResult(
        documents_processed=1,
        chunks_upserted=3,
        stale_chunks_deleted=1,
        total_chunks=3,
    )

    # 8. Verify recovered database
    assert get_stored_contents(store, document_id) == {
        "refund.md::0": "X" * 12,
        "refund.md::1": "Y" * 12,
        "refund.md::2": "Z" * 12,
    }

    assert store.count() == 3


def test_recovery_after_partial_delete_failure(
    pipeline: IngestionPipeline,
    store: ChromaVectorStore,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = "refund.md"

    old_content = "A" * 12 + "B" * 12 + "C" * 12 + "D" * 12 + "E" * 12 + "F" * 12

    new_content = "X" * 12

    path = write_document(
        root,
        document_id,
        old_content,
    )

    # 1. Configure storage batching
    monkeypatch.setattr(store, "_max_batch_size", 2)

    # 2. Initial ingestion
    initial_result = pipeline.ingest(root)

    assert initial_result.total_chunks == 6

    assert get_stored_contents(store, document_id) == {
        "refund.md::0": "A" * 12,
        "refund.md::1": "B" * 12,
        "refund.md::2": "C" * 12,
        "refund.md::3": "D" * 12,
        "refund.md::4": "E" * 12,
        "refund.md::5": "F" * 12,
    }

    # 3. Shorten document to one chunk
    path.write_text(new_content, encoding="utf-8")

    original_error = RuntimeError("Second delete batch failed")

    # 4. Inject failure into second deletion batch
    with monkeypatch.context() as patch:
        delete_spy = Mock(
            wraps=store._collection.delete,
            side_effect=[DEFAULT, original_error],
        )

        patch.setattr(
            store._collection,
            "delete",
            delete_spy,
        )

        with pytest.raises(IngestionError) as exc_info:
            pipeline.ingest(root)

        # 5. Verify error propagation
        assert exc_info.value.__cause__ is original_error
        assert "Deletion" in str(exc_info.value)
        assert document_id in str(exc_info.value)

        assert delete_spy.call_count == 2

        assert delete_spy.call_args_list[0].kwargs["ids"] == [
            "refund.md::1",
            "refund.md::2",
        ]

        assert delete_spy.call_args_list[1].kwargs["ids"] == [
            "refund.md::3",
            "refund.md::4",
        ]

        # 6. Verify actual partially deleted database
        assert store.count() == 4

        assert get_stored_contents(store, document_id) == {
            "refund.md::0": "X" * 12,
            "refund.md::3": "D" * 12,
            "refund.md::4": "E" * 12,
            "refund.md::5": "F" * 12,
        }

    # 7. Retry ingestion
    result = pipeline.ingest(root)

    assert result == IngestionResult(
        documents_processed=1,
        chunks_upserted=1,
        stale_chunks_deleted=3,
        total_chunks=1,
    )

    # 8. Verify fully recovered database
    assert get_stored_contents(store, document_id) == {
        "refund.md::0": "X" * 12,
    }

    assert store.count() == 1
