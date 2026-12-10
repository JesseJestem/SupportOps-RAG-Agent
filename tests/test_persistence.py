import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

COMMON_SCRIPT = dedent(
    """
    import math
    import sys

    import chromadb

    from supportops.ingestion.models import Chunk
    from supportops.storage.chroma_store import ChromaVectorStore


    db_path = sys.argv[1]

    client = chromadb.PersistentClient(path=db_path)

    store = ChromaVectorStore(
        client=client,
        embedding_model="test-embedding-model",
        dimensions=3,
        collection_name="persistence_test",
    )

    chunks = [
        Chunk(
            chunk_id="billing/refund.md::0",
            document_id="billing/refund.md",
            title="Refund policy",
            category="billing",
            file_type="md",
            source="billing/refund.md",
            content="Refund policy",
            chunk_index=0,
            start_char=0,
            end_char=len("Refund policy"),
        ),
        Chunk(
            chunk_id="account/password.md::0",
            document_id="account/password.md",
            title="Password reset",
            category="account",
            file_type="md",
            source="account/password.md",
            content="Password reset",
            chunk_index=0,
            start_char=0,
            end_char=len("Password reset"),
        ),
    ]
    """
)


WRITE_SCRIPT = COMMON_SCRIPT + dedent(
    """
    assert store.count() == 0

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    store.upsert(
        chunks=chunks,
        embeddings=embeddings,
    )

    assert store.count() == 2

    print("WRITE_OK")
    """
)


READ_SCRIPT = COMMON_SCRIPT + dedent(
    """
    # Verify collection configuration
    assert store.embedding_model == "test-embedding-model"
    assert store.dimensions == 3

    # Verify persistent record count
    assert store.count() == 2

    # Verify persistent IDs
    assert store.get_chunk_ids("billing/refund.md") == [
        "billing/refund.md::0"
    ]

    assert store.get_chunk_ids("account/password.md") == [
        "account/password.md::0"
    ]

    # Verify vector search
    hits = store.query(
        embedding=[1.0, 0.0, 0.0],
        top_k=2,
    )

    assert len(hits) == 2

    # Verify text, IDs and all metadata fields
    assert hits[0].chunk == chunks[0]
    assert hits[1].chunk == chunks[1]

    # Verify cosine distances
    assert math.isclose(
        hits[0].distance,
        0.0,
        abs_tol=1e-6,
    )

    assert math.isclose(
        hits[1].distance,
        1.0,
        abs_tol=1e-6,
    )

    # Verify metadata filtering after restart
    filtered_hits = store.query(
        embedding=[1.0, 0.0, 0.0],
        top_k=2,
        category="account",
    )

    assert len(filtered_hits) == 1
    assert filtered_hits[0].chunk == chunks[1]

    print("READ_OK")
    """
)


def run_python_process(
    script: str,
    db_path: Path,
) -> str:
    try:
        result = subprocess.run(
            [sys.executable, "-c", script, str(db_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.CalledProcessError as exc:
        pytest.fail(
            f"Python subprocess failed: {exc.returncode}\n"
            f"stdout:\n{exc.stdout}\n"
            f"stderr:\n{exc.stderr}"
        )

    return result.stdout


def test_persistence_across_processes(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "chroma"

    # Process A: create and populate persistent storage
    write_output = run_python_process(
        WRITE_SCRIPT,
        db_path,
    )

    assert "WRITE_OK" in write_output
    assert db_path.is_dir()

    # Process B: reopen and validate persistent storage
    read_output = run_python_process(
        READ_SCRIPT,
        db_path,
    )

    assert "READ_OK" in read_output
