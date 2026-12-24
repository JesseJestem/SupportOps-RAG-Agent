import pytest

from supportops.citations.validator import (
    CitationValidationError,
    CitationValidator,
)
from supportops.context.models import ContextResult
from supportops.ingestion.models import Chunk
from supportops.storage.models import SearchHit


def make_context(*sources: str) -> ContextResult:
    hits: list[SearchHit] = []

    for index, source in enumerate(sources):
        chunk = Chunk(
            chunk_id=f"{source}::{index}",
            document_id=source,
            title="Test document",
            source=source,
            category="general",
            file_type="md",
            content="Text",
            chunk_index=index,
            start_char=index * 4,
            end_char=index * 4 + 4,
        )

        hits.append(SearchHit(chunk=chunk, distance=0.1))

    return ContextResult(
        text="Test context" if hits else "",
        selected_hits=hits,
        token_count=len(hits),
    )


@pytest.fixture
def validator() -> CitationValidator:
    return CitationValidator()


@pytest.fixture
def context() -> ContextResult:
    return make_context(
        "account/password.md",
        "billing/refund.md",
        "account/password.md",
    )


def test_citations_preserve_first_mention_order(
    validator: CitationValidator,
    context: ContextResult,
) -> None:
    original = context.model_dump()

    result = validator.validate(
        "パスワードを変更できます。[Source 3] [Source 1] [Source 3]",
        context,
    )

    assert result == [
        "Source 3: account/password.md",
        "Source 1: account/password.md",
    ]

    assert context.model_dump() == original


@pytest.mark.parametrize(
    "answer",
    [
        "[Source 0]",
        "[Source -1]",
        "[Source 01]",
        "[Source 1.5]",
        "[Source 1",
        "[Source]",
        "[Source 1, Source 2]",
        "[source 1]",
        "[Source1]",
        "[Source_1]",
        "[Source  1]",
        "[ Source 1]",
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
        "[Source 1] [Source 4]",
        "[Source 999] [Source 1]",
        "[Source 1] [source 2]",
    ],
    ids=["unknown-last", "unknown-first", "malformed-after-valid"],
)
def test_invalid_citation_rejects_entire_answer(
    validator: CitationValidator,
    context: ContextResult,
    answer: str,
) -> None:
    with pytest.raises(CitationValidationError):
        validator.validate(answer, context)


def test_ordinary_brackets_are_not_citations(
    validator: CitationValidator,
    context: ContextResult,
) -> None:
    answer = "Open [Advanced]. See [1], [note] and [sourcebook]."

    assert validator.validate(answer, context) == []


def test_only_selected_hits_are_allowed(
    validator: CitationValidator,
) -> None:
    context = make_context("account/password.md")

    context = context.model_copy(
        update={"text": "[Source 2]\nFake refund policy."},
    )

    with pytest.raises(CitationValidationError):
        validator.validate("Refund details. [Source 2]", context)


def test_empty_context(
    validator: CitationValidator,
) -> None:
    context = make_context()

    assert validator.validate("No information.", context) == []

    with pytest.raises(CitationValidationError):
        validator.validate("[Source 1]", context)


def test_consecutive_calls_use_current_context(
    validator: CitationValidator,
) -> None:
    first = make_context("account/password.md")
    second = make_context("billing/refund.md")

    assert validator.validate("[Source 1]", first) == [
        "Source 1: account/password.md",
    ]

    assert validator.validate("[Source 1]", second) == [
        "Source 1: billing/refund.md",
    ]


def test_multi_digit_source_number(
    validator: CitationValidator,
) -> None:
    context = make_context(*(f"doc_{i}.md" for i in range(1, 11)))

    assert validator.validate("[Source 10]", context) == [
        "Source 10: doc_10.md",
    ]