from typing import cast
from unittest.mock import Mock, patch

import pytest
import tiktoken
from pydantic import ValidationError

from supportops.context.builder import ContextBuilder
from supportops.context.models import ContextResult
from supportops.ingestion.models import Chunk
from supportops.storage.models import SearchHit

ENCODING_NAME = "o200k_base"


def count_tokens(
    text: str,
    encoding_name: str,
) -> int:
    return len(tiktoken.get_encoding(encoding_name).encode_ordinary(text))


@pytest.fixture
def builder() -> ContextBuilder:
    return ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=2000,
    )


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


def expected_block(
    hit: SearchHit,
    source_number: int = 1,
) -> str:
    chunk = hit.chunk

    return (
        f"[Source {source_number}]\n"
        f"Title: {chunk.title}\n"
        f"Source: {chunk.source}\n"
        f"Chunk ID: {chunk.chunk_id}\n"
        f"Content:\n{chunk.content}"
    )


def expected_context(
    hits: list[SearchHit],
) -> str:
    return "\n\n".join(
        expected_block(hit, source_number) for source_number, hit in enumerate(hits, start=1)
    )


def assert_valid_budget(
    result: ContextResult,
    max_tokens: int,
) -> None:
    assert result.token_count <= max_tokens

    assert result.token_count == count_tokens(
        result.text,
        encoding_name=ENCODING_NAME,
    )


def assert_empty_context(
    result: ContextResult,
) -> None:
    assert result == ContextResult(
        text="",
        selected_hits=[],
        token_count=0,
    )


def test_valid_constructor() -> None:
    builder = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=1000,
    )

    assert isinstance(builder, ContextBuilder)


def test_default_token_budget() -> None:
    builder = ContextBuilder(encoding_name=ENCODING_NAME)

    hit = make_hit("Password reset instructions.")

    result = builder.build([hit])

    assert result.selected_hits == [hit]
    assert_valid_budget(result, 2000)

    oversized_hit = make_hit("word " * 3000)

    assert (
        count_tokens(
            expected_block(oversized_hit),
            encoding_name=ENCODING_NAME,
        )
        > 2000
    )

    assert_empty_context(builder.build([oversized_hit]))


def test_encoding_name_whitespace_normalization() -> None:
    builder = ContextBuilder(
        encoding_name=f"  {ENCODING_NAME}  ",
        max_tokens=1000,
    )

    result = builder.build([make_hit()])

    assert len(result.selected_hits) == 1
    assert_valid_budget(result, 1000)


@pytest.mark.parametrize(
    "encoding_name",
    ["", "   ", "\n\t"],
)
def test_empty_encoding_name(encoding_name: str) -> None:
    with pytest.raises(ValueError, match="encoding_name must not be empty"):
        ContextBuilder(
            encoding_name=encoding_name,
        )


@pytest.mark.parametrize(
    "encoding_name",
    [None, 123, True],
)
def test_invalid_encoding_name_type(encoding_name: object) -> None:
    with pytest.raises(TypeError, match="encoding_name must be a string"):
        ContextBuilder(
            encoding_name=cast(str, encoding_name),
        )


def test_unknown_encoding_name() -> None:
    with pytest.raises(ValueError, match="unknown-test-encoding") as exc_info:
        ContextBuilder(
            encoding_name="unknown-test-encoding",
        )

    assert isinstance(exc_info.value.__cause__, ValueError)


def test_encoding_loaded_once_per_builder() -> None:
    encoding = Mock(spec=tiktoken.Encoding)
    encoding.encode_ordinary.return_value = [1, 2, 3]

    with patch(
        "supportops.context.builder.get_encoding",
        return_value=encoding,
    ) as get_encoding_mock:
        builder = ContextBuilder(
            encoding_name=ENCODING_NAME,
        )

        get_encoding_mock.assert_called_once_with(ENCODING_NAME)

        first_hit = make_hit(chunk_index=0)
        second_hit = make_hit(chunk_index=1)

        first_result = builder.build([first_hit, second_hit])
        second_result = builder.build([first_hit])

        get_encoding_mock.assert_called_once_with(ENCODING_NAME)

        assert encoding.encode_ordinary.call_count == 3
        assert first_result.token_count == 3
        assert second_result.token_count == 3
        assert first_result.selected_hits == [first_hit, second_hit]
        assert second_result.selected_hits == [first_hit]


def test_encoding_receives_normalized_name() -> None:
    with patch(
        "supportops.context.builder.get_encoding",
    ) as get_encoding_mock:
        ContextBuilder(
            encoding_name="  cl100k_base  ",
        )

        get_encoding_mock.assert_called_once_with("cl100k_base")


def test_encoding_error_preserves_original_cause() -> None:
    original_error = ValueError("Unknown encoding")

    with (
        patch(
            "supportops.context.builder.get_encoding",
            side_effect=original_error,
        ),
        pytest.raises(ValueError, match="invalid-encoding") as exc_info,
    ):
        ContextBuilder(
            encoding_name="invalid-encoding",
        )

    assert exc_info.value.__cause__ is original_error


def test_encode_ordinary_receives_full_candidate_text() -> None:
    encoding = Mock(spec=tiktoken.Encoding)
    encoding.encode_ordinary.return_value = [1, 2, 3]

    first_hit = make_hit(chunk_index=0)
    second_hit = make_hit(chunk_index=1)

    with patch(
        "supportops.context.builder.get_encoding",
        return_value=encoding,
    ):
        builder = ContextBuilder(
            encoding_name=ENCODING_NAME,
        )

        result = builder.build([first_hit, second_hit])

    assert encoding.encode_ordinary.call_count == 2

    assert encoding.encode_ordinary.call_args_list[0].args == (expected_block(first_hit),)
    assert encoding.encode_ordinary.call_args_list[1].args == (
        expected_context([first_hit, second_hit]),
    )

    assert result.text == expected_context([first_hit, second_hit])
    assert result.token_count == 3


@pytest.mark.parametrize(
    "max_tokens",
    [0, -1],
)
def test_invalid_token_budget_value(
    max_tokens: int,
) -> None:
    with pytest.raises(ValueError):
        ContextBuilder(
            encoding_name=ENCODING_NAME,
            max_tokens=max_tokens,
        )


@pytest.mark.parametrize(
    "max_tokens",
    [True, False, 1.5, "2000"],
)
def test_invalid_token_budget_type(
    max_tokens: object,
) -> None:
    with pytest.raises(TypeError):
        ContextBuilder(
            encoding_name=ENCODING_NAME,
            max_tokens=cast(int, max_tokens),
        )


def test_valid_empty_context_result() -> None:
    result = ContextResult(
        text="",
        selected_hits=[],
        token_count=0,
    )

    assert_empty_context(result)


def test_valid_nonempty_context_result() -> None:
    hit = make_hit()
    text = expected_block(hit)

    result = ContextResult(
        text=text,
        selected_hits=[hit],
        token_count=count_tokens(
            text,
            encoding_name=ENCODING_NAME,
        ),
    )

    assert result.text == text
    assert result.selected_hits == [hit]
    assert result.token_count > 0


@pytest.mark.parametrize(
    "token_count",
    [-1, True, False, 1.5, "10"],
)
def test_invalid_context_result_token_count(
    token_count: object,
) -> None:
    with pytest.raises(ValidationError):
        ContextResult(
            text="Context",
            selected_hits=[make_hit()],
            token_count=cast(int, token_count),
        )


@pytest.mark.parametrize(
    ("text", "has_hits", "token_count"),
    [
        ("Context", False, 0),
        ("Context", False, 10),
        ("", False, 10),
        ("   ", False, 0),
        ("\n\t", False, 0),
        ("", True, 10),
        ("   ", True, 10),
        ("Context", True, 0),
    ],
)
def test_inconsistent_context_result(
    text: str,
    has_hits: bool,
    token_count: int,
) -> None:
    hits = [make_hit()] if has_hits else []

    with pytest.raises(ValidationError):
        ContextResult(
            text=text,
            selected_hits=hits,
            token_count=token_count,
        )


def test_single_chunk_formatting(
    builder: ContextBuilder,
) -> None:
    hit = make_hit(
        content="Navigate to account settings.",
        title="Password Reset",
    )

    result = builder.build([hit])

    expected = (
        "[Source 1]\n"
        "Title: Password Reset\n"
        "Source: account/password_reset.md\n"
        "Chunk ID: account/password_reset.md::0\n"
        "Content:\n"
        "Navigate to account settings."
    )

    assert result.text == expected
    assert result.selected_hits == [hit]

    assert_valid_budget(result, 2000)


def test_multiple_chunks_formatting(
    builder: ContextBuilder,
) -> None:
    hits = [
        make_hit(
            "Password instructions.",
            document_id="account/password.md",
            title="Password Reset",
        ),
        make_hit(
            "Refund instructions.",
            document_id="billing/refund.md",
            title="Refund Policy",
        ),
    ]

    result = builder.build(hits)

    expected = expected_block(hits[0], 1) + "\n\n" + expected_block(hits[1], 2)

    assert result.text == expected
    assert result.selected_hits == hits

    assert result.text.count("[Source ") == 2

    assert_valid_budget(result, 2000)


def test_preserves_source_metadata_and_content(
    builder: ContextBuilder,
) -> None:
    content = (
        "\n  ## Password Reset\nFollow these steps:\n\n1. Open settings.\n2. Reset password.  \n"
    )

    hit = make_hit(
        content=content,
        title="Account Security",
        distance=0.173,
    )

    result = builder.build([hit])

    assert result.selected_hits == [hit]

    selected = result.selected_hits[0]

    assert selected.chunk == hit.chunk
    assert selected.distance == 0.173

    assert result.text.endswith(content)

    assert "Title: Account Security" in result.text
    assert "Distance:" not in result.text

    assert_valid_budget(result, 2000)


def test_empty_input(
    builder: ContextBuilder,
) -> None:
    result = builder.build([])

    assert_empty_context(result)
    assert_valid_budget(result, 2000)


def test_all_chunks_fit(
    builder: ContextBuilder,
) -> None:
    hits = [
        make_hit(
            "Password reset",
            chunk_index=0,
        ),
        make_hit(
            "Account settings",
            chunk_index=1,
        ),
        make_hit(
            "Security settings",
            chunk_index=2,
        ),
    ]

    result = builder.build(hits)

    assert result.selected_hits == hits
    assert result.text == expected_context(hits)

    assert_valid_budget(result, 2000)


def test_chunk_fits_exact_token_budget() -> None:
    hit = make_hit()

    required_tokens = count_tokens(
        expected_block(hit),
        encoding_name=ENCODING_NAME,
    )

    builder = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=required_tokens,
    )

    result = builder.build([hit])

    assert result.selected_hits == [hit]
    assert result.token_count == required_tokens
    assert result.text == expected_block(hit)

    assert_valid_budget(result, required_tokens)


def test_budget_one_token_below_required() -> None:
    hit = make_hit()

    required_tokens = count_tokens(
        expected_block(hit),
        encoding_name=ENCODING_NAME,
    )

    max_tokens = required_tokens - 1

    builder = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=max_tokens,
    )

    result = builder.build([hit])

    assert_empty_context(result)
    assert_valid_budget(result, max_tokens)


def test_first_chunk_exceeds_budget() -> None:
    oversized = make_hit(
        content="Very long document content. " * 500,
        chunk_index=0,
    )

    small = make_hit(
        content="Short content.",
        chunk_index=1,
    )

    max_tokens = count_tokens(
        expected_block(small),
        encoding_name=ENCODING_NAME,
    )

    assert (
        count_tokens(
            expected_block(oversized),
            encoding_name=ENCODING_NAME,
        )
        > max_tokens
    )

    builder = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=max_tokens,
    )

    result = builder.build(
        [oversized, small],
    )

    assert result.selected_hits == [small]
    assert result.text == expected_block(small, 1)

    assert "[Source 2]" not in result.text

    assert_valid_budget(result, max_tokens)


def test_oversized_middle_chunk_is_skipped() -> None:
    first = make_hit(
        content="First relevant content.",
        chunk_index=0,
    )

    oversized = make_hit(
        content="Oversized document content. " * 500,
        chunk_index=1,
    )

    last = make_hit(
        content="Last relevant content.",
        chunk_index=2,
    )

    expected = expected_context([first, last])

    max_tokens = count_tokens(
        expected,
        encoding_name=ENCODING_NAME,
    )

    oversized_candidate = expected_context(
        [first, oversized],
    )

    assert (
        count_tokens(
            oversized_candidate,
            encoding_name=ENCODING_NAME,
        )
        > max_tokens
    )

    builder = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=max_tokens,
    )

    result = builder.build(
        [first, oversized, last],
    )

    assert result.selected_hits == [first, last]
    assert result.text == expected

    assert "[Source 1]" in result.text
    assert "[Source 2]" in result.text
    assert "[Source 3]" not in result.text

    assert oversized.chunk.chunk_id not in result.text

    assert result.token_count == max_tokens

    assert_valid_budget(result, max_tokens)


def test_all_chunks_exceed_budget() -> None:
    builder = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=1,
    )

    hits = [
        make_hit("First content.", chunk_index=0),
        make_hit("Second content.", chunk_index=1),
        make_hit("Third content.", chunk_index=2),
    ]

    result = builder.build(hits)

    assert_empty_context(result)
    assert_valid_budget(result, 1)


def test_formatting_overhead_is_included() -> None:
    hit = make_hit(content="Password reset.")

    content_tokens = count_tokens(
        hit.chunk.content,
        encoding_name=ENCODING_NAME,
    )

    full_block_tokens = count_tokens(
        expected_block(hit),
        encoding_name=ENCODING_NAME,
    )

    assert full_block_tokens > content_tokens

    builder = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=content_tokens,
    )

    result = builder.build([hit])

    assert_empty_context(result)
    assert_valid_budget(result, content_tokens)


def test_combined_context_exact_budget() -> None:
    hits = [
        make_hit(
            "Password reset instructions.",
            chunk_index=0,
        ),
        make_hit(
            "Security instructions.",
            chunk_index=1,
        ),
    ]

    expected = expected_context(hits)

    max_tokens = count_tokens(
        expected,
        encoding_name=ENCODING_NAME,
    )

    builder = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=max_tokens,
    )

    result = builder.build(hits)

    assert result.selected_hits == hits
    assert result.text == expected
    assert result.token_count == max_tokens

    assert_valid_budget(result, max_tokens)


def test_combined_context_one_token_below_budget() -> None:
    first = make_hit(
        "Password instructions.",
        chunk_index=0,
    )

    second = make_hit(
        "Security instructions.",
        chunk_index=1,
    )

    expected = expected_context([first, second])

    max_tokens = (
        count_tokens(
            expected,
            encoding_name=ENCODING_NAME,
        )
        - 1
    )

    assert (
        count_tokens(
            expected_block(first),
            encoding_name=ENCODING_NAME,
        )
        <= max_tokens
    )

    builder = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=max_tokens,
    )

    result = builder.build([first, second])

    assert result.selected_hits == [first]
    assert result.text == expected_block(first)

    assert_valid_budget(result, max_tokens)


def test_duplicate_chunk_id_is_excluded(
    builder: ContextBuilder,
) -> None:
    hit = make_hit()

    result = builder.build(
        [hit, hit, hit],
    )

    assert result.selected_hits == [hit]
    assert result.text == expected_block(hit)

    assert result.text.count("[Source ") == 1

    assert_valid_budget(result, 2000)


def test_first_duplicate_occurrence_is_preserved(
    builder: ContextBuilder,
) -> None:
    first = make_hit(
        content="Original content.",
        distance=0.2,
    )

    duplicate = make_hit(
        content="Replacement content.",
        distance=0.1,
    )

    assert first.chunk.chunk_id == duplicate.chunk.chunk_id

    result = builder.build(
        [first, duplicate],
    )

    assert result.selected_hits == [first]
    assert result.selected_hits[0].distance == 0.2

    assert "Original content." in result.text
    assert "Replacement content." not in result.text

    assert_valid_budget(result, 2000)


def test_duplicate_after_oversized_chunk_is_skipped() -> None:
    oversized = make_hit(
        content="Long content. " * 500,
        chunk_index=0,
    )

    duplicate = make_hit(
        content="Short duplicate.",
        chunk_index=0,
    )

    unique = make_hit(
        content="Unique content.",
        chunk_index=1,
    )

    max_tokens = max(
        count_tokens(
            expected_block(duplicate),
            encoding_name=ENCODING_NAME,
        ),
        count_tokens(
            expected_block(unique),
            encoding_name=ENCODING_NAME,
        ),
    )

    assert (
        count_tokens(
            expected_block(oversized),
            encoding_name=ENCODING_NAME,
        )
        > max_tokens
    )

    builder = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=max_tokens,
    )

    result = builder.build(
        [oversized, duplicate, unique],
    )

    assert result.selected_hits == [unique]
    assert result.text == expected_block(unique)

    assert_valid_budget(result, max_tokens)


def test_different_chunks_of_same_document_are_retained(
    builder: ContextBuilder,
) -> None:
    first = make_hit(
        content="First part of the document.",
        chunk_index=0,
    )

    second = make_hit(
        content="Second part of the document.",
        chunk_index=1,
    )

    assert first.chunk.document_id == second.chunk.document_id

    assert first.chunk.chunk_id != second.chunk.chunk_id

    result = builder.build([first, second])

    assert result.selected_hits == [first, second]

    assert len(result.selected_hits) == 2

    assert result.text == expected_context(
        [first, second],
    )

    assert_valid_budget(result, 2000)


def test_original_ranking_is_preserved(
    builder: ContextBuilder,
) -> None:
    hits = [
        make_hit(
            "First result",
            chunk_index=0,
            distance=0.3,
        ),
        make_hit(
            "Second result",
            chunk_index=1,
            distance=0.1,
        ),
        make_hit(
            "Third result",
            chunk_index=2,
            distance=0.2,
        ),
    ]

    result = builder.build(hits)

    assert result.selected_hits == hits

    assert [hit.distance for hit in result.selected_hits] == [0.3, 0.1, 0.2]

    assert result.text == expected_context(hits)

    assert_valid_budget(result, 2000)


def test_build_does_not_mutate_input(
    builder: ContextBuilder,
) -> None:
    hits = [
        make_hit(
            "First content.",
            chunk_index=0,
        ),
        make_hit(
            "Second content.",
            chunk_index=1,
        ),
    ]

    original_hits = list(hits)

    original_data = [hit.model_dump() for hit in hits]

    builder.build(hits)

    assert hits == original_hits

    assert [hit.model_dump() for hit in hits] == original_data


def test_repeated_build_is_deterministic(
    builder: ContextBuilder,
) -> None:
    hits = [
        make_hit(
            "First content.",
            chunk_index=0,
        ),
        make_hit(
            "Second content.",
            chunk_index=1,
        ),
    ]

    first_result = builder.build(hits)
    second_result = builder.build(hits)

    assert first_result == second_result

    assert_valid_budget(first_result, 2000)
    assert_valid_budget(second_result, 2000)


def test_consecutive_build_calls_are_independent(
    builder: ContextBuilder,
) -> None:
    first = make_hit(
        content="Password instructions.",
        document_id="account/password.md",
    )

    second = make_hit(
        content="Refund instructions.",
        document_id="billing/refund.md",
    )

    first_result = builder.build([first])
    second_result = builder.build([second])
    empty_result = builder.build([])

    assert first_result.selected_hits == [first]
    assert first_result.text == expected_block(first)

    assert second_result.selected_hits == [second]
    assert second_result.text == expected_block(second)

    assert "Password instructions." not in second_result.text

    assert_empty_context(empty_result)


@pytest.mark.parametrize(
    "content",
    [
        "パスワードをリセットする方法。",
        "Інструкція зі скидання пароля.",
        "Password reset 🔐 — account settings.",
    ],
)
def test_unicode_content(
    builder: ContextBuilder,
    content: str,
) -> None:
    hit = make_hit(content=content)

    result = builder.build([hit])

    assert result.selected_hits == [hit]
    assert result.text.endswith(content)

    assert_valid_budget(result, 2000)


@pytest.mark.parametrize(
    "content",
    [
        "Literal <|endoftext|> marker.",
        "Literal <|im_start|> marker.",
    ],
)
def test_special_token_like_content(
    builder: ContextBuilder,
    content: str,
) -> None:
    hit = make_hit(content=content)

    result = builder.build([hit])

    assert result.selected_hits == [hit]
    assert result.text.endswith(content)

    assert_valid_budget(result, 2000)


def test_extend_preserves_sources_and_returns_only_new_content(
    builder: ContextBuilder,
) -> None:
    first = make_hit("First document.", chunk_index=0)
    second = make_hit("Second document.", chunk_index=1)
    third = make_hit("Third document.", chunk_index=2)

    previous = builder.build([first, second])
    original = previous.model_copy(deep=True)

    updated = builder.extend(previous, [second, third])

    assert previous == original
    assert updated.selected_hits == [first, second, third]

    assert builder.get_added_text(previous, updated) == expected_block(
        third,
        source_number=3,
    )


def test_extend_respects_shared_token_budget(
    builder: ContextBuilder,
) -> None:
    first = make_hit("First document.", chunk_index=0)
    second = make_hit("Second document.", chunk_index=1)

    previous = builder.build([first])

    limited_builder = ContextBuilder(
        encoding_name=ENCODING_NAME,
        max_tokens=previous.token_count,
    )

    updated = limited_builder.extend(previous, [second])

    assert updated == previous
    assert limited_builder.get_added_text(previous, updated) == ""


def test_extend_empty_context_returns_entire_added_text(
    builder: ContextBuilder,
) -> None:
    previous = builder.build([])
    hit = make_hit()

    updated = builder.extend(previous, [hit])

    assert updated.selected_hits == [hit]
    assert builder.get_added_text(previous, updated) == expected_block(hit)
