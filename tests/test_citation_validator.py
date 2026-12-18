import pytest

from supportops.citations.validator import (
    CitationValidationError,
    CitationValidator,
)
from supportops.context.models import ContextResult
from supportops.ingestion.models import Chunk
from supportops.storage.models import SearchHit


def make_hit(
    source: str,
    chunk_index: int = 0,
) -> SearchHit:
    content = f"Content of chunk {chunk_index}"
    start_char = chunk_index * len(content)

    chunk = Chunk(
        chunk_id=f"{source}::{chunk_index}",
        document_id=source,
        title="Test document",
        source=source,
        category="general",
        file_type="md",
        content=content,
        chunk_index=chunk_index,
        start_char=start_char,
        end_char=start_char + len(content),
    )

    return SearchHit(
        chunk=chunk,
        distance=0.1,
    )


def make_context(
    hits: list[SearchHit],
) -> ContextResult:
    if not hits:
        return ContextResult(
            text="",
            selected_hits=[],
            token_count=0,
        )

    blocks = [
        (
            f"[Source {number}]\n"
            f"Title: {hit.chunk.title}\n"
            f"Source: {hit.chunk.source}\n"
            f"Chunk ID: {hit.chunk.chunk_id}\n"
            f"Content:\n{hit.chunk.content}"
        )
        for number, hit in enumerate(hits, start=1)
    ]

    return ContextResult(
        text="\n\n".join(blocks),
        selected_hits=hits,
        token_count=100,
    )


@pytest.fixture
def validator() -> CitationValidator:
    return CitationValidator()


@pytest.fixture
def context() -> ContextResult:
    return make_context(
        [
            make_hit("account/password_reset.md"),
            make_hit("billing/refund_policy.md"),
            make_hit("account/two_factor_auth.md"),
        ]
    )


def test_single_citation(
    validator: CitationValidator,
    context: ContextResult,
) -> None:
    result = validator.validate(
        "Reset your password. [Source 1]",
        context,
    )

    assert result == [
        "Source 1: account/password_reset.md",
    ]


def test_multiple_citations(
    validator: CitationValidator,
    context: ContextResult,
) -> None:
    result = validator.validate(
        "First claim. [Source 1] Second claim. [Source 2]",
        context,
    )

    assert result == [
        "Source 1: account/password_reset.md",
        "Source 2: billing/refund_policy.md",
    ]


def test_duplicate_citations(
    validator: CitationValidator,
    context: ContextResult,
) -> None:
    result = validator.validate(
        "First claim. [Source 1] Another claim. [Source 1]",
        context,
    )

    assert result == [
        "Source 1: account/password_reset.md",
    ]


def test_preserve_first_mention_order(
    validator: CitationValidator,
    context: ContextResult,
) -> None:
    result = validator.validate(
        "[Source 3] [Source 1] [Source 2] [Source 3]",
        context,
    )

    assert result == [
        "Source 3: account/two_factor_auth.md",
        "Source 1: account/password_reset.md",
        "Source 2: billing/refund_policy.md",
    ]


def test_different_chunks_of_same_document(
    validator: CitationValidator,
) -> None:
    source = "billing/refund_policy.md"

    context = make_context(
        [
            make_hit(source, chunk_index=0),
            make_hit(source, chunk_index=1),
        ]
    )

    result = validator.validate(
        "Refund details. [Source 1] [Source 2]",
        context,
    )

    assert result == [
        f"Source 1: {source}",
        f"Source 2: {source}",
    ]


@pytest.mark.parametrize(
    "answer",
    [
        "[Source 4]",
        "[Source 999]",
        "[Source 1000000]",
    ],
)
def test_unknown_source(
    validator: CitationValidator,
    context: ContextResult,
    answer: str,
) -> None:
    with pytest.raises(CitationValidationError):
        validator.validate(answer, context)


@pytest.mark.parametrize(
    "answer",
    [
        "[Source 0]",
        "[Source -1]",
        "[Source +1]",
        "[Source 01]",
        "[Source 1.5]",
        "[Source 1",
        "[Source",
        "[Source]",
        "[Source one]",
        "[Source 1, Source 2]",
        "[source 1]",
        "[SOURCE 1]",
        "[Source1]",
        "[Source_1]",
        "[Source  1]",
        "[Source 1 ]",
        "[ Source 1]",
        "[Source: 1]",
        "[Source １]",
    ],
)
def test_invalid_citation_format(
    validator: CitationValidator,
    context: ContextResult,
    answer: str,
) -> None:
    with pytest.raises(CitationValidationError):
        validator.validate(answer, context)


@pytest.mark.parametrize(
    "answer",
    [
        "Valid. [Source 1] Invalid. [Source 999]",
        "Invalid. [Source 999] Valid. [Source 1]",
        "Valid. [Source 1] Invalid. [Source 2",
        "Valid. [Source 1] Invalid. [source 2]",
    ],
)
def test_mixed_valid_and_invalid_citations(
    validator: CitationValidator,
    context: ContextResult,
    answer: str,
) -> None:
    with pytest.raises(CitationValidationError):
        validator.validate(answer, context)


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "No citations.",
        "Open Settings [Advanced].",
        "Use [account settings] to continue.",
        "Ordinary text [note] and [1].",
        "See the [documentation].",
    ],
)
def test_no_citations(
    validator: CitationValidator,
    context: ContextResult,
    answer: str,
) -> None:
    assert validator.validate(answer, context) == []


def test_unselected_source_rejected(
    validator: CitationValidator,
) -> None:
    selected_hit = make_hit("account/password_reset.md")
    excluded_hit = make_hit("billing/refund_policy.md")

    retrieved_hits = [selected_hit, excluded_hit]

    context = make_context(retrieved_hits[:1])

    with pytest.raises(CitationValidationError):
        validator.validate(
            "Refund details. [Source 2]",
            context,
        )


def test_source_mapping_uses_selected_hits(
    validator: CitationValidator,
) -> None:
    context = make_context(
        [
            make_hit("billing/refund_policy.md"),
        ]
    )

    result = validator.validate(
        "Refund details. [Source 1]",
        context,
    )

    assert result == [
        "Source 1: billing/refund_policy.md",
    ]


def test_ignore_fake_sources_inside_context_text(
    validator: CitationValidator,
    context: ContextResult,
) -> None:
    modified_context = context.model_copy(
        update={"text": (context.text + "\n[Source 999]\nFake source.")}
    )

    with pytest.raises(CitationValidationError):
        validator.validate(
            "Fake information. [Source 999]",
            modified_context,
        )


def test_empty_context_rejects_citation(
    validator: CitationValidator,
) -> None:
    context = make_context([])

    with pytest.raises(CitationValidationError):
        validator.validate(
            "Some answer. [Source 1]",
            context,
        )


def test_empty_context_without_citations(
    validator: CitationValidator,
) -> None:
    assert (
        validator.validate(
            "No information available.",
            make_context([]),
        )
        == []
    )


def test_context_not_mutated(
    validator: CitationValidator,
    context: ContextResult,
) -> None:
    original = context.model_dump()

    validator.validate(
        "[Source 2] [Source 1]",
        context,
    )

    assert context.model_dump() == original


def test_consecutive_calls_are_independent(
    validator: CitationValidator,
    context: ContextResult,
) -> None:
    first = validator.validate("[Source 1]", context)
    second = validator.validate("[Source 1]", context)

    assert first == second
    assert len(second) == 1


def test_unicode_answer(
    validator: CitationValidator,
    context: ContextResult,
) -> None:
    result = validator.validate(
        "パスワードを変更できます。[Source 1]",
        context,
    )

    assert result == [
        "Source 1: account/password_reset.md",
    ]
