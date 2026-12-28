import subprocess
import sys
from pathlib import Path

import chromadb
import pytest

from supportops.ingestion.models import Chunk
from supportops.storage.chroma_store import ChromaVectorStore

MODEL = "test-embedding-model"
DIMENSIONS = 3


def make_chunk(document_id: str, content: str) -> Chunk:
    return Chunk(
        chunk_id=f"{document_id}::0",
        document_id=document_id,
        title=content,
        category=document_id.split("/")[0],
        file_type="md",
        source=document_id,
        content=content,
        chunk_index=0,
        start_char=0,
        end_char=len(content),
    )


def run_storage_operation(operation: str, db_path: Path) -> None:
    if not __debug__:
        raise RuntimeError("Persistence checks require enabled assertions")

    store = ChromaVectorStore(
        client=chromadb.PersistentClient(path=str(db_path)),
        embedding_model=MODEL,
        dimensions=DIMENSIONS,
        collection_name="persistence_test",
    )

    chunks = [
        make_chunk("billing/refund.md", "Refund policy"),
        make_chunk("account/password.md", "Password reset"),
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    if operation == "write":
        assert store.count() == 0

        store.upsert(chunks, embeddings)

        assert store.count() == len(chunks)
        return

    if operation != "read":
        raise ValueError(f"Unknown operation: {operation}")

    assert store.count() == len(chunks)
    assert store.embedding_model == MODEL
    assert store.dimensions == DIMENSIONS

    for chunk in chunks:
        assert store.get_chunk_ids(chunk.document_id) == [chunk.chunk_id]

    hits = store.query(embeddings[0], top_k=2)

    assert [hit.chunk for hit in hits] == chunks
    assert [hit.distance for hit in hits] == pytest.approx(
        [0.0, 1.0],
        abs=1e-6,
    )

    filtered = store.query(
        embeddings[0],
        top_k=2,
        category="account",
    )

    assert [hit.chunk for hit in filtered] == [chunks[1]]


def test_persistence_across_processes(tmp_path: Path) -> None:
    db_path = tmp_path / "chroma"

    for operation in ("write", "read"):
        result = subprocess.run(
            [sys.executable, __file__, operation, str(db_path)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

        assert result.returncode == 0, (
            f"Persistence operation failed: {operation}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )

        assert db_path.is_dir()


if __name__ == "__main__":
    run_storage_operation(sys.argv[1], Path(sys.argv[2]))
