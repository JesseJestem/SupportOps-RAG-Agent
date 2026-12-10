import itertools

import pytest
from pydantic import ValidationError

from supportops.ingestion.chunker import (
    chunk_document,
    chunk_documents,
)
from supportops.ingestion.models import Chunk, Document


def make_document(
    content: str,
    document_id: str = "billing/refund.md",
) -> Document:
    return Document(
        document_id=document_id,
        title="Refund Policy",
        source=document_id,
        category="billing",
        file_type="md",
        content=content,
    )


@pytest.fixture
def document() -> Document:
    return make_document("ABCDEFGHIJKLMNOPQRST")


# Basic chunking


def test_single_chunk() -> None:
    document = make_document("Hello")

    chunks = chunk_document(document, chunk_size=10, chunk_overlap=2)

    assert len(chunks) == 1
    assert chunks[0].content == "Hello"
    assert chunks[0].start_char == 0
    assert chunks[0].end_char == 5


def test_exact_chunk_size(document: Document) -> None:
    chunks = chunk_document(document, chunk_size=20, chunk_overlap=5)

    assert len(chunks) == 1
    assert chunks[0].content == document.content


def test_multiple_chunks(document: Document) -> None:
    chunks = chunk_document(document, chunk_size=8, chunk_overlap=3)

    assert [chunk.content for chunk in chunks] == [
        "ABCDEFGH",
        "FGHIJKLM",
        "KLMNOPQR",
        "PQRST",
    ]

    assert [(chunk.start_char, chunk.end_char) for chunk in chunks] == [
        (0, 8),
        (5, 13),
        (10, 18),
        (15, 20),
    ]


def test_chunk_overlap(document: Document) -> None:
    chunks = chunk_document(document, chunk_size=8, chunk_overlap=3)

    for previous, current in itertools.pairwise(chunks):
        assert previous.content[-3:] == current.content[:3]
        assert previous.end_char - current.start_char == 3


def test_zero_overlap(document: Document) -> None:
    chunks = chunk_document(document, chunk_size=5, chunk_overlap=0)

    assert len(chunks) == 4

    assert [chunk.content for chunk in chunks] == [
        "ABCDE",
        "FGHIJ",
        "KLMNO",
        "PQRST",
    ]

    assert "".join(chunk.content for chunk in chunks) == (document.content)


def test_final_chunk() -> None:
    document = make_document("ABCDEFGHIJKLMN")

    chunks = chunk_document(document, chunk_size=8, chunk_overlap=3)

    assert [chunk.content for chunk in chunks] == [
        "ABCDEFGH",
        "FGHIJKLM",
        "KLMN",
    ]

    assert chunks[-1].end_char == len(document.content)

    exact_document = make_document("ABCDEFGHIJKLM")

    exact_chunks = chunk_document(exact_document, chunk_size=8, chunk_overlap=3)

    assert [chunk.content for chunk in exact_chunks] == [
        "ABCDEFGH",
        "FGHIJKLM",
    ]


# Parameter validation


@pytest.mark.parametrize(
    "chunk_size,chunk_overlap",
    [
        (0, 0),
        (-1, 0),
        (10, -1),
        (10, 10),
        (10, 11),
    ],
)
def test_invalid_chunk_parameters(
    document: Document,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    with pytest.raises(ValueError):
        chunk_document(
            document,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    with pytest.raises(ValueError):
        chunk_documents(
            [],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


# Chunk size and offsets


def test_maximum_chunk_size(document: Document) -> None:
    chunks = chunk_document(document, chunk_size=8, chunk_overlap=3)

    assert chunks
    assert all(0 < len(chunk.content) <= 8 for chunk in chunks)


def test_character_offsets(document: Document) -> None:
    chunks = chunk_document(document, chunk_size=8, chunk_overlap=3)

    covered_positions: set[int] = set()

    for chunk in chunks:
        assert 0 <= chunk.start_char < chunk.end_char
        assert chunk.end_char <= len(document.content)

        assert chunk.content == document.content[chunk.start_char : chunk.end_char]

        assert len(chunk.content) == (chunk.end_char - chunk.start_char)

        covered_positions.update(range(chunk.start_char, chunk.end_char))

    expected_positions = {
        index for index, char in enumerate(document.content) if not char.isspace()
    }

    assert expected_positions <= covered_positions


# Metadata and identifiers


def test_metadata_propagation(document: Document) -> None:
    chunks = chunk_document(document, chunk_size=8, chunk_overlap=3)

    assert chunks

    for chunk in chunks:
        assert isinstance(chunk, Chunk)
        assert chunk.document_id == document.document_id
        assert chunk.title == document.title
        assert chunk.source == document.source
        assert chunk.category == document.category
        assert chunk.file_type == document.file_type


def test_stable_chunk_ids(document: Document) -> None:
    first = chunk_document(document, chunk_size=8, chunk_overlap=3)

    second = chunk_document(document, chunk_size=8, chunk_overlap=3)

    assert first == second

    assert [chunk.chunk_id for chunk in first] == [
        f"{document.document_id}::{index}" for index in range(len(first))
    ]


def test_unique_chunk_ids(document: Document) -> None:
    second_document = make_document(
        document.content,
        document_id="billing/subscription.md",
    )

    chunks = chunk_documents(
        [document, second_document],
        chunk_size=8,
        chunk_overlap=3,
    )

    chunk_ids = [chunk.chunk_id for chunk in chunks]

    assert len(chunks) == 8
    assert len(chunk_ids) == len(set(chunk_ids))


def test_sequential_chunk_indices(document: Document) -> None:
    chunks = chunk_document(document, chunk_size=8, chunk_overlap=3)

    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2, 3]


# Whitespace and Unicode


def test_skip_whitespace_only_chunks() -> None:
    document = make_document("ABCD    EFGH")

    chunks = chunk_document(document, chunk_size=4, chunk_overlap=0)

    assert [chunk.content for chunk in chunks] == [
        "ABCD",
        "EFGH",
    ]

    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert [chunk.start_char for chunk in chunks] == [0, 8]
    assert [chunk.end_char for chunk in chunks] == [4, 12]


def test_unicode_chunking() -> None:
    document = make_document("  日本語\nПривет世界  ")

    chunks = chunk_document(document, chunk_size=5, chunk_overlap=0)

    assert [chunk.content for chunk in chunks] == [
        "  日本語",
        "\nПрив",
        "ет世界 ",
    ]

    assert [(chunk.start_char, chunk.end_char) for chunk in chunks] == [
        (0, 5),
        (5, 10),
        (10, 15),
    ]

    for chunk in chunks:
        assert len(chunk.content) <= 5

        assert chunk.content == document.content[chunk.start_char : chunk.end_char]


# Immutability


def test_no_document_mutation(document: Document) -> None:
    original_data = document.model_dump()

    chunk_document(document, chunk_size=8, chunk_overlap=3)

    assert document.model_dump() == original_data


# Multiple documents


def test_chunk_multiple_documents() -> None:
    first = make_document(
        "ABCDEFGHIJ",
        document_id="billing/first.md",
    )

    second = make_document(
        "12345",
        document_id="billing/second.md",
    )

    chunks = chunk_documents(
        [first, second],
        chunk_size=5,
        chunk_overlap=0,
    )

    assert len(chunks) == 3
    assert all(isinstance(chunk, Chunk) for chunk in chunks)

    assert [chunk.content for chunk in chunks] == [
        "ABCDE",
        "FGHIJ",
        "12345",
    ]

    assert [chunk.document_id for chunk in chunks] == [
        first.document_id,
        first.document_id,
        second.document_id,
    ]

    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 0]


def test_empty_document_list() -> None:
    assert chunk_documents([], chunk_size=500, chunk_overlap=100) == []


# Chunk model validation


@pytest.mark.parametrize(
    "updates",
    [
        {"chunk_index": -1},
        {"start_char": -1},
        {"end_char": 0},
        {"start_char": 4},
        {"end_char": 10},
        {"content": ""},
        {"content": "   "},
    ],
    ids=[
        "negative-index",
        "negative-start",
        "equal-offsets",
        "reversed-offsets",
        "length-mismatch",
        "empty-content",
        "whitespace-content",
    ],
)
def test_chunk_model_validation(
    updates: dict[str, object],
) -> None:
    data: dict[str, object] = {
        "chunk_id": "billing/refund.md::0",
        "document_id": "billing/refund.md",
        "title": "Refund Policy",
        "source": "billing/refund.md",
        "category": "billing",
        "file_type": "md",
        "content": "ABC",
        "chunk_index": 0,
        "start_char": 0,
        "end_char": 3,
    }

    # Ensure the original data is valid.
    Chunk.model_validate(data)

    data.update(updates)

    with pytest.raises(ValidationError):
        Chunk.model_validate(data)
