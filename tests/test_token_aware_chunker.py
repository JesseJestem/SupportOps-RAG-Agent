from itertools import pairwise

import pytest
import tiktoken

from supportops.ingestion.chunker import (
    chunk_document_by_tokens,
    chunk_documents_by_tokens,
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
    return make_document("Customers can request refunds within 14 days. " * 20)


@pytest.fixture
def encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


# Basic chunking


def test_single_chunk() -> None:
    document = make_document("hello world")

    chunks = chunk_document_by_tokens(
        document,
        max_tokens=10,
        chunk_size=100,
        chunk_overlap=10,
    )

    assert len(chunks) == 1
    assert chunks[0].content == document.content
    assert chunks[0].start_char == 0
    assert chunks[0].end_char == len(document.content)


def test_long_document(document: Document) -> None:
    chunks = chunk_document_by_tokens(
        document,
        max_tokens=16,
        chunk_size=100,
        chunk_overlap=10,
    )

    assert len(chunks) > 1
    assert chunks[0].start_char == 0

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_window_shrinks_when_token_limit_exceeded(
    document: Document,
    encoding: tiktoken.Encoding,
) -> None:
    original_window = document.content[:100]

    assert len(encoding.encode_ordinary(original_window)) > 4

    chunks = chunk_document_by_tokens(
        document,
        max_tokens=4,
        chunk_size=100,
        chunk_overlap=10,
    )

    assert chunks
    assert len(chunks[0].content) < 100

    assert len(encoding.encode_ordinary(chunks[0].content)) <= 4


# Token and character limits


@pytest.mark.parametrize(
    "text,model",
    [
        ("Refund policy and subscription plans. " * 20, "text-embedding-3-small"),
        ("日本語の文章を処理します。" * 20, "text-embedding-3-small"),
        ("Привет! 日本語 🙂 " * 20, "gpt-4o"),
    ],
    ids=["english", "japanese", "mixed-model"],
)
def test_chunk_limits(text: str, model: str) -> None:
    document = make_document(text)
    encoding = tiktoken.encoding_for_model(model)

    chunks = chunk_document_by_tokens(
        document,
        max_tokens=8,
        chunk_size=80,
        chunk_overlap=15,
        model=model,
    )

    assert chunks

    for chunk in chunks:
        token_count = len(encoding.encode_ordinary(chunk.content))

        assert token_count <= 8
        assert 0 < len(chunk.content) <= 80


# Character offsets and coverage


def test_character_offsets_and_coverage() -> None:
    document = make_document("ABCD" + " " * 40 + "日本語\nПривет" + " " * 20 + "END")

    chunks = chunk_document_by_tokens(
        document,
        max_tokens=8,
        chunk_size=12,
        chunk_overlap=4,
    )

    covered_positions: set[int] = set()

    for chunk in chunks:
        assert 0 <= chunk.start_char < chunk.end_char
        assert chunk.end_char <= len(document.content)

        assert chunk.content == document.content[chunk.start_char : chunk.end_char]

        covered_positions.update(range(chunk.start_char, chunk.end_char))

    expected_positions = {
        index for index, char in enumerate(document.content) if not char.isspace()
    }

    assert expected_positions <= covered_positions


def test_unicode_chunking() -> None:
    document = make_document("日本語Привет🙂世界")

    chunks = chunk_document_by_tokens(
        document,
        max_tokens=4,
        chunk_size=20,
        chunk_overlap=0,
    )

    assert "".join(chunk.content for chunk in chunks) == document.content

    for chunk in chunks:
        assert chunk.content == document.content[chunk.start_char : chunk.end_char]


def test_skip_whitespace_only_windows() -> None:
    document = make_document("ABCD    EFGH")

    chunks = chunk_document_by_tokens(
        document,
        max_tokens=20,
        chunk_size=4,
        chunk_overlap=0,
    )

    assert [chunk.content for chunk in chunks] == [
        "ABCD",
        "EFGH",
    ]

    assert [chunk.chunk_index for chunk in chunks] == [0, 1]

    assert [chunk.start_char for chunk in chunks] == [0, 8]


# Parameter validation


@pytest.mark.parametrize(
    "max_tokens,chunk_size,chunk_overlap",
    [
        (0, 100, 10),
        (-1, 100, 10),
        (10, 0, 0),
        (10, -1, 0),
        (10, 100, -1),
        (10, 100, 100),
        (10, 100, 101),
    ],
)
def test_invalid_parameters(
    document: Document,
    max_tokens: int,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    with pytest.raises(ValueError):
        chunk_document_by_tokens(
            document,
            max_tokens=max_tokens,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    with pytest.raises(ValueError):
        chunk_documents_by_tokens(
            [],
            max_tokens=max_tokens,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


def test_single_character_exceeds_token_budget(
    encoding: tiktoken.Encoding,
) -> None:
    document = make_document("🧑")

    assert len(document.content) == 1

    assert len(encoding.encode_ordinary(document.content)) > 1

    with pytest.raises(ValueError):
        chunk_document_by_tokens(
            document,
            max_tokens=1,
            chunk_size=10,
            chunk_overlap=2,
        )


# Dynamic overlap


def test_short_windows_with_large_overlap(
    encoding: tiktoken.Encoding,
) -> None:
    document = make_document("🙂" * 30)

    chunks = chunk_document_by_tokens(
        document,
        max_tokens=2,
        chunk_size=10,
        chunk_overlap=9,
    )

    assert chunks
    assert len(chunks) <= len(document.content)
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(document.content)

    for previous, current in pairwise(chunks):
        assert current.start_char > previous.start_char
        assert current.start_char <= previous.end_char

        actual_overlap = previous.end_char - current.start_char

        assert actual_overlap <= len(previous.content) // 2

    for chunk in chunks:
        assert len(encoding.encode_ordinary(chunk.content)) <= 2


# Metadata and stable identifiers


def test_metadata_and_stable_ids(
    document: Document,
) -> None:
    first = chunk_document_by_tokens(
        document,
        max_tokens=16,
        chunk_size=100,
        chunk_overlap=10,
    )

    second = chunk_document_by_tokens(
        document,
        max_tokens=16,
        chunk_size=100,
        chunk_overlap=10,
    )

    assert first
    assert first == second

    for index, chunk in enumerate(first):
        assert isinstance(chunk, Chunk)

        assert chunk.chunk_id == (f"{document.document_id}::{index}")

        assert chunk.chunk_index == index
        assert chunk.document_id == document.document_id
        assert chunk.title == document.title
        assert chunk.source == document.source
        assert chunk.category == document.category
        assert chunk.file_type == document.file_type


def test_no_document_mutation(
    document: Document,
) -> None:
    original_data = document.model_dump()

    chunk_document_by_tokens(
        document,
        max_tokens=8,
        chunk_size=100,
        chunk_overlap=10,
    )

    assert document.model_dump() == original_data


# Batch processing


def test_multiple_documents() -> None:
    first = make_document(
        "First document. " * 10,
        document_id="billing/first.md",
    )

    second = make_document(
        "Second document. " * 10,
        document_id="billing/second.md",
    )

    chunks = chunk_documents_by_tokens(
        [first, second],
        max_tokens=8,
        chunk_size=50,
        chunk_overlap=10,
    )

    expected = chunk_document_by_tokens(
        first,
        max_tokens=8,
        chunk_size=50,
        chunk_overlap=10,
    ) + chunk_document_by_tokens(
        second,
        max_tokens=8,
        chunk_size=50,
        chunk_overlap=10,
    )

    assert chunks
    assert chunks == expected
    assert all(isinstance(chunk, Chunk) for chunk in chunks)

    chunk_ids = [chunk.chunk_id for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_empty_document_list_and_unknown_model() -> None:
    assert chunk_documents_by_tokens([]) == []

    model = "unknown-test-model"

    with pytest.raises(KeyError):
        chunk_documents_by_tokens([], model=model)

    with pytest.raises(KeyError):
        chunk_document_by_tokens(
            make_document("Hello"),
            model=model,
        )


def test_batch_model_propagation() -> None:
    document = make_document("🙂" * 10)

    parameters = {
        "max_tokens": 1,
        "chunk_size": 4,
        "chunk_overlap": 0,
    }

    expected = chunk_document_by_tokens(
        document,
        **parameters,
        model="gpt-4o",
    )

    actual = chunk_documents_by_tokens(
        [document],
        **parameters,
        model="gpt-4o",
    )

    assert actual == expected
