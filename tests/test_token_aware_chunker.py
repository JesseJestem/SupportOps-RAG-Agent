from itertools import pairwise

import pytest
import tiktoken

from supportops.ingestion.chunker import (
    chunk_document_by_tokens,
    chunk_documents_by_tokens,
)
from supportops.ingestion.models import Document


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
    "text,model",
    [
        ("Refund policy and subscription plans. " * 10, "text-embedding-3-small"),
        ("日本語の文章を処理します。" * 10, "text-embedding-3-small"),
        ("Привет! 日本語 🙂 " * 10, "gpt-4o"),
    ],
    ids=["english", "japanese", "mixed-model"],
)
def test_token_limits_and_text_coverage(text: str, model: str) -> None:
    document = make_document(text)
    original = document.model_dump()
    encoding = tiktoken.encoding_for_model(model)

    max_tokens = 8
    chunk_size = 80

    assert len(encoding.encode_ordinary(text[:chunk_size])) > max_tokens

    chunks = chunk_document_by_tokens(
        document,
        max_tokens=max_tokens,
        chunk_size=chunk_size,
        chunk_overlap=10,
        model=model,
    )

    assert len(chunks) > 1
    assert document.model_dump() == original

    covered: set[int] = set()

    for index, chunk in enumerate(chunks):
        assert chunk.chunk_index == index
        assert 0 <= chunk.start_char < chunk.end_char <= len(text)
        assert chunk.content == text[chunk.start_char : chunk.end_char]
        assert 0 < len(chunk.content) <= chunk_size
        assert len(encoding.encode_ordinary(chunk.content)) <= max_tokens

        covered.update(range(chunk.start_char, chunk.end_char))

    required = {i for i, char in enumerate(text) if not char.isspace()}

    assert required <= covered


def test_skip_whitespace_only_windows() -> None:
    document = make_document("ABCD    EFGH")

    chunks = chunk_document_by_tokens(
        document,
        max_tokens=20,
        chunk_size=4,
        chunk_overlap=0,
    )

    assert [
        (chunk.chunk_index, chunk.start_char, chunk.content)
        for chunk in chunks
    ] == [
        (0, 0, "ABCD"),
        (1, 8, "EFGH"),
    ]


def test_dynamic_overlap_preserves_progress() -> None:
    document = make_document("🙂" * 20)
    overlap = 9

    chunks = chunk_document_by_tokens(
        document,
        max_tokens=4,
        chunk_size=10,
        chunk_overlap=overlap,
    )

    assert 1 < len(chunks) <= len(document.content)
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(document.content)

    for previous, current in pairwise(chunks):
        actual_overlap = previous.end_char - current.start_char

        assert current.start_char > previous.start_char
        assert actual_overlap == min(overlap, len(previous.content) // 2)

    assert any(
        previous.end_char > current.start_char
        for previous, current in pairwise(chunks)
    )


def test_single_character_exceeds_token_budget() -> None:
    document = make_document("🧑")
    encoding = tiktoken.get_encoding("cl100k_base")

    assert len(encoding.encode_ordinary(document.content)) > 1

    with pytest.raises(ValueError):
        chunk_document_by_tokens(document, max_tokens=1)


@pytest.mark.parametrize(
    "max_tokens,chunk_size,chunk_overlap",
    [
        (0, 100, 10),
        (10, 0, 0),
        (10, 100, 100),
    ],
    ids=["invalid-budget", "invalid-size", "invalid-overlap"],
)
def test_invalid_parameters(
    max_tokens: int,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    with pytest.raises(ValueError):
        chunk_document_by_tokens(
            make_document("Example"),
            max_tokens=max_tokens,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


def test_batch_preserves_metadata_and_stable_ids() -> None:
    first = make_document("ABCDEF", "billing/first.md")
    second = make_document("ABC", "billing/second.md")
    documents = [first, second]

    chunks = chunk_documents_by_tokens(
        documents,
        max_tokens=10,
        chunk_size=4,
        chunk_overlap=1,
    )

    assert [
        (chunk.chunk_id, chunk.chunk_index, chunk.content)
        for chunk in chunks
    ] == [
        ("billing/first.md::0", 0, "ABCD"),
        ("billing/first.md::1", 1, "DEF"),
        ("billing/second.md::0", 0, "ABC"),
    ]

    for chunk, document in zip(chunks, [first, first, second], strict=True):
        assert chunk.document_id == document.document_id
        assert chunk.title == document.title
        assert chunk.source == document.source
        assert chunk.category == document.category
        assert chunk.file_type == document.file_type

    assert chunks == chunk_documents_by_tokens(
        documents,
        max_tokens=10,
        chunk_size=4,
        chunk_overlap=1,
    )


def test_batch_uses_requested_model() -> None:
    document = make_document("🙂" * 10)
    model = "gpt-4o"

    encoding = tiktoken.encoding_for_model(model)
    default_encoding = tiktoken.get_encoding("cl100k_base")

    assert len(encoding.encode_ordinary("🙂")) == 1
    assert len(default_encoding.encode_ordinary("🙂")) > 1

    chunks = chunk_documents_by_tokens(
        [document],
        max_tokens=1,
        chunk_size=4,
        chunk_overlap=0,
        model=model,
    )

    assert "".join(chunk.content for chunk in chunks) == document.content

    for chunk in chunks:
        assert len(encoding.encode_ordinary(chunk.content)) <= 1


def test_empty_document_list() -> None:
    assert chunk_documents_by_tokens([]) == []


def test_empty_batch_still_validates_parameters() -> None:
    with pytest.raises(ValueError):
        chunk_documents_by_tokens([], max_tokens=0)


def test_unknown_model() -> None:
    model = "unknown-test-model"

    with pytest.raises(KeyError):
        chunk_document_by_tokens(make_document("Hello"), model=model)

    with pytest.raises(KeyError):
        chunk_documents_by_tokens([], model=model)