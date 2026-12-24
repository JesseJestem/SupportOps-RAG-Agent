from typing import cast

import pytest
import tiktoken
from pydantic import ValidationError

from supportops.context.builder import ContextBuilder
from supportops.context.models import ContextResult
from supportops.ingestion.models import Chunk
from supportops.storage.models import SearchHit

ENCODING_NAME = "o200k_base"


def count_tokens(text: str) -> int:
    encoding = tiktoken.get_encoding(ENCODING_NAME)
    return len(encoding.encode(text, disallowed_special=()))


@pytest.fixture
def builder() -> ContextBuilder:
    return ContextBuilder(encoding_name=ENCODING_NAME)


def make_hit(
    content: str = "Password reset instructions.",
    *,
    document_id: str = "account/password_reset.md",
    title: str = "Password Reset",
    chunk_index: int = 0,
    distance: float = 0.1,
) -> SearchHit:
    return SearchHit(
        chunk=Chunk(
            chunk_id=f"{document_id}::{chunk_index}",
            document_id=document_id,
            title=title,
            category=document_id.split("/", 1)[0],
            file_type="md",
            source=document_id,
            content=content,
            chunk_index=chunk_index,
            start_char=0,
            end_char=len(content),
        ),
        distance=distance,
    )


def expected_block(hit: SearchHit, number: int = 1) -> str:
    chunk = hit.chunk

    return (
        f"[Source {number}]\n"
        f"Title: {chunk.title}\n"
        f"Source: {chunk.source}\n"
        f"Chunk ID: {chunk.chunk_id}\n"
        f"Content:\n{chunk.content}"
    )


# Configuration and model validation


@pytest.mark.parametrize(
    "encoding,budget,error",
    [
        ("   ", 100, ValueError),
        (None, 100, TypeError),
        (ENCODING_NAME, 0, ValueError),
        (ENCODING_NAME, True, TypeError),
        (ENCODING_NAME, "100", TypeError),
    ],
    ids=[
        "blank-encoding",
        "invalid-encoding-type",
        "zero-budget",
        "boolean-budget",
        "string-budget",
    ],
)
def test_invalid_builder_configuration(
    encoding: object,
    budget: object,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        ContextBuilder(
            encoding_name=cast(str, encoding),
            max_tokens=cast(int, budget),
        )


def test_unknown_encoding_preserves_cause() -> None:
    with pytest.raises(ValueError) as exc_info:
        ContextBuilder(encoding_name="unknown-test-encoding")

    assert isinstance(exc_info.value.__cause__, ValueError)


@pytest.mark.parametrize(
    "text,has_hits,token_count",
    [
        ("Context", False, 0),
        ("", False, 1),
        ("   ", True, 1),
        ("Context", True, 0),
        ("Context", True, -1),
        ("Context", True, True),
    ],
    ids=[
        "text-without-hits",
        "tokens-without-hits",
        "blank-text-with-hits",
        "zero-tokens-with-hits",
        "negative-token-count",
        "boolean-token-count",
    ],
)
def test_invalid_context_result(
    text: str,
    has_hits: bool,
    token_count: int,
) -> None:
    with pytest.raises(ValidationError):
        ContextResult(
            text=text,
            selected_hits=[make_hit()] if has_hits else [],
            token_count=token_count,
        )


# Formatting and token budget


def test_context_formatting_and_token_count() -> None:
    builder = ContextBuilder(encoding_name=f"  {ENCODING_NAME}  ")

    first = make_hit("パスワードをリセットしてください。🔐")
    second = make_hit(
        "Відновлення пароля. <|endoftext|>",
        document_id="billing/refund.md",
        title="Refund Policy",
    )

    result = builder.build([first, second])

    expected = "\n\n".join(
        [
            expected_block(first, 1),
            expected_block(second, 2),
        ]
    )

    assert result.text == expected
    assert result.selected_hits == [first, second]
    assert result.token_count == count_tokens(expected)


@pytest.mark.parametrize(
    "source_count,budget_delta,expected_count",
    [
        (1, 0, 1),
        (1, -1, 0),
        (2, 0, 2),
        (2, -1, 1),
    ],
    ids=[
        "single-exact-budget",
        "single-one-token-short",
        "combined-exact-budget",
        "combined-one-token-short",
    ],
)
def test_token_budget_boundaries(
    source_count: int,
    budget_delta: int,
    expected_count: int,
) -> None:
    hits = [make_hit(chunk_index=i) for i in range(source_count)]

    full_text = "\n\n".join(
        expected_block(hit, i)
        for i, hit in enumerate(hits, start=1)
    )

    budget = count_tokens(full_text) + budget_delta

    builder = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=budget,
    )

    result = builder.build(hits)

    expected_hits = hits[:expected_count]
    expected_text = "\n\n".join(
        expected_block(hit, i)
        for i, hit in enumerate(expected_hits, start=1)
    )

    assert result.selected_hits == expected_hits
    assert result.text == expected_text
    assert result.token_count == count_tokens(expected_text)
    assert result.token_count <= budget


def test_oversized_chunk_is_skipped_without_source_gaps() -> None:
    first = make_hit("First document.", chunk_index=0)
    oversized = make_hit("word " * 3000, chunk_index=1)
    last = make_hit("Last document.", chunk_index=2)

    expected = "\n\n".join(
        [
            expected_block(first, 1),
            expected_block(last, 2),
        ]
    )

    builder = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=count_tokens(expected),
    )

    result = builder.build([first, oversized, last])

    assert result.selected_hits == [first, last]
    assert result.text == expected
    assert result.token_count == count_tokens(expected)


# Deduplication and state isolation


def test_duplicate_after_oversized_chunk_is_skipped() -> None:
    oversized = make_hit("word " * 3000, chunk_index=0)
    duplicate = make_hit("Short duplicate.", chunk_index=0)
    unique = make_hit("Unique content.", chunk_index=1)

    builder = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=200,
    )

    result = builder.build([oversized, duplicate, unique])

    assert result.selected_hits == [unique]
    assert result.text == expected_block(unique)


def test_deduplication_preserves_ranking_and_isolation(
    builder: ContextBuilder,
) -> None:
    first = make_hit("First.", chunk_index=1, distance=0.8)
    second = make_hit("Second.", chunk_index=0, distance=0.1)
    duplicate = make_hit("Duplicate.", chunk_index=1, distance=0.05)

    hits = [first, second, duplicate]
    original = [hit.model_dump() for hit in hits]

    result = builder.build(hits)

    assert result.selected_hits == [first, second]
    assert [hit.model_dump() for hit in hits] == original

    assert builder.build(hits) == result

    independent = builder.build([duplicate])

    assert independent.selected_hits == [duplicate]
    assert independent.text == expected_block(duplicate)

    assert builder.build([]) == ContextResult(
        text="",
        selected_hits=[],
        token_count=0,
    )


# Incremental agent context


def test_extend_preserves_sources_and_returns_only_new_text(
    builder: ContextBuilder,
) -> None:
    first = make_hit("First.", chunk_index=0)
    second = make_hit("Second.", chunk_index=1)
    third = make_hit("Third.", chunk_index=2)

    previous = builder.build([first, second])
    original = previous.model_copy(deep=True)

    updated = builder.extend(previous, [second, third])

    assert previous == original
    assert updated.selected_hits == [first, second, third]
    assert updated.text == previous.text + "\n\n" + expected_block(third, 3)
    assert updated.token_count == count_tokens(updated.text)

    assert builder.get_added_text(previous, updated) == expected_block(third, 3)


def test_extend_respects_shared_token_budget(
    builder: ContextBuilder,
) -> None:
    first = make_hit("First.", chunk_index=0)
    second = make_hit("Second.", chunk_index=1)

    previous = builder.build([first])

    limited = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=previous.token_count,
    )

    updated = limited.extend(previous, [second])

    assert updated == previous
    assert limited.get_added_text(previous, updated) == ""


def test_extend_empty_context(builder: ContextBuilder) -> None:
    previous = builder.build([])
    hit = make_hit()

    updated = builder.extend(previous, [hit])

    assert updated.selected_hits == [hit]
    assert builder.get_added_text(previous, updated) == expected_block(hit)


def test_extend_rejects_loss_of_previous_sources(
    builder: ContextBuilder,
) -> None:
    previous = builder.build([make_hit()])

    limited = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=1,
    )

    with pytest.raises(ValueError):
        limited.extend(previous, [])


def test_added_text_rejects_incompatible_context(
    builder: ContextBuilder,
) -> None:
    previous = builder.build([make_hit("Original.")])
    unrelated = builder.build([make_hit("Different.", chunk_index=1)])

    with pytest.raises(ValueError):
        builder.get_added_text(previous, unrelated)