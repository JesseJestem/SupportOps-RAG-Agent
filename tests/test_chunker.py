import pytest
from pydantic import ValidationError

from supportops.ingestion.chunker import chunk_document, chunk_documents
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


@pytest.mark.parametrize(
    "content,overlap,expected_ranges",
    [
        ("ABC", 2, [(0, 3)]),
        ("ABCD", 2, [(0, 4)]),
        ("ABCDEF", 2, [(0, 4), (2, 6)]),
        ("ABCDEFG", 2, [(0, 4), (2, 6), (4, 7)]),
        (" 日本語\nПривет ", 0, [(0, 4), (4, 8), (8, 12)]),
    ],
    ids=[
        "short-document",
        "exact-size",
        "exact-final-boundary",
        "partial-final-chunk",
        "unicode-zero-overlap",
    ],
)
def test_chunk_boundaries(
    content: str,
    overlap: int,
    expected_ranges: list[tuple[int, int]],
) -> None:
    document = make_document(content)
    original = document.model_dump()

    chunks = chunk_document(document, chunk_size=4, chunk_overlap=overlap)

    assert [
        (chunk.start_char, chunk.end_char, chunk.content)
        for chunk in chunks
    ] == [
        (start, end, content[start:end])
        for start, end in expected_ranges
    ]

    assert document.model_dump() == original


def test_skip_whitespace_only_chunks() -> None:
    document = make_document("ABCD    EFGH")

    chunks = chunk_document(document, chunk_size=4, chunk_overlap=0)

    assert [
        (chunk.chunk_index, chunk.start_char, chunk.end_char, chunk.content)
        for chunk in chunks
    ] == [
        (0, 0, 4, "ABCD"),
        (1, 8, 12, "EFGH"),
    ]


def test_chunk_documents_preserves_metadata_and_ids() -> None:
    first = make_document("ABCDEF", "billing/first.md")
    second = make_document("ABC", "billing/second.md")

    documents = [first, second]

    chunks = chunk_documents(documents, chunk_size=4, chunk_overlap=2)

    assert [
        (chunk.chunk_id, chunk.chunk_index, chunk.content)
        for chunk in chunks
    ] == [
        ("billing/first.md::0", 0, "ABCD"),
        ("billing/first.md::1", 1, "CDEF"),
        ("billing/second.md::0", 0, "ABC"),
    ]

    for chunk, document in zip(chunks, [first, first, second], strict=True):
        assert chunk.document_id == document.document_id
        assert chunk.title == document.title
        assert chunk.source == document.source
        assert chunk.category == document.category
        assert chunk.file_type == document.file_type

    assert chunks == chunk_documents(documents, chunk_size=4, chunk_overlap=2)


@pytest.mark.parametrize(
    "chunk_size,chunk_overlap",
    [
        (0, 0),
        (4, -1),
        (4, 4),
        (4, 5),
    ],
    ids=["zero-size", "negative-overlap", "equal-overlap", "excessive-overlap"],
)
def test_invalid_chunk_parameters(
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    with pytest.raises(ValueError):
        chunk_document(
            make_document("Example"),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


def test_empty_document_list() -> None:
    assert chunk_documents([]) == []


def test_empty_document_list_still_validates_parameters() -> None:
    with pytest.raises(ValueError):
        chunk_documents([], chunk_size=4, chunk_overlap=4)


@pytest.mark.parametrize(
    "updates",
    [
        {"chunk_index": -1},
        {"start_char": -1, "end_char": 2},
        {"end_char": 4},
        {"content": "   "},
    ],
    ids=[
        "negative-index",
        "negative-start",
        "length-mismatch",
        "blank-content",
    ],
)
def test_invalid_chunk_model(updates: dict[str, object]) -> None:
    chunk = chunk_document(make_document("ABC"))[0]
    data = chunk.model_dump()

    with pytest.raises(ValidationError):
        Chunk.model_validate({**data, **updates})