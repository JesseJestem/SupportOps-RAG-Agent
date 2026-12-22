import pytest
from pydantic import ValidationError

from supportops.tools.models import (
    KnowledgeSearchArgs,
    KnowledgeSearchResult,
    ToolCall,
)

FIELDS = ("call_id", "name", "arguments")
INVALID_TYPES: tuple[object, ...] = (123, 1.5, True, None, b"hello", [], {})
BLANK = ("", "   ", "\n\t", "\u3000")


@pytest.fixture
def payload() -> dict[str, object]:
    return {
        "call_id": "call_123",
        "name": "search_knowledge_base",
        "arguments": '{"query":"password reset"}',
    }


def test_valid_call(payload: dict[str, object]) -> None:
    assert ToolCall.model_validate(payload).model_dump() == payload


@pytest.mark.parametrize("field", FIELDS)
def test_missing_field(payload: dict[str, object], field: str) -> None:
    del payload[field]
    with pytest.raises(ValidationError):
        ToolCall.model_validate(payload)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("value", BLANK + INVALID_TYPES)
def test_invalid_field(payload: dict[str, object], field: str, value: object) -> None:
    payload[field] = value
    with pytest.raises(ValidationError):
        ToolCall.model_validate(payload)


@pytest.mark.parametrize("field", ["call_id", "name"])
@pytest.mark.parametrize("value", [" abc", "abc ", "\tabc", "abc\n"])
def test_identifier_whitespace(
    payload: dict[str, object],
    field: str,
    value: str,
) -> None:
    payload[field] = value
    with pytest.raises(ValidationError):
        ToolCall.model_validate(payload)


def test_extra_call_field(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ToolCall.model_validate({**payload, "confirmed": True})


def test_unknown_tool(payload: dict[str, object]) -> None:
    payload["name"] = "unknown_tool"
    assert ToolCall.model_validate(payload).name == "unknown_tool"


@pytest.mark.parametrize("raw", ['  {"query": "パスワード"}\n', "{invalid json", "{}"])
def test_raw_arguments(payload: dict[str, object], raw: str) -> None:
    payload["arguments"] = raw
    assert ToolCall.model_validate(payload).arguments == raw


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("password reset", "password reset"),
        ("  password  reset\t", "password  reset"),
        ("\u3000パスワードを変更したい\n", "パスワードを変更したい"),
        ("a", "a"),
        ("a" * 2000, "a" * 2000),
        ("  " + "あ" * 2000 + "\t", "あ" * 2000),
    ],
    ids=["plain", "spacing", "japanese", "minimum", "maximum", "maximum-after-strip"],
)
def test_valid_query(raw: str, expected: str) -> None:
    assert KnowledgeSearchArgs(query=raw).query == expected


@pytest.mark.parametrize("value", BLANK + INVALID_TYPES)
def test_invalid_query(value: object) -> None:
    with pytest.raises(ValidationError):
        KnowledgeSearchArgs.model_validate({"query": value})


def test_query_too_long() -> None:
    with pytest.raises(ValidationError):
        KnowledgeSearchArgs(query=" " + "a" * 2001 + " ")


def test_missing_query() -> None:
    with pytest.raises(ValidationError):
        KnowledgeSearchArgs.model_validate({})


@pytest.mark.parametrize("extra", [{"top_k": 5}, {"confirmed": True}])
def test_extra_search_fields(extra: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        KnowledgeSearchArgs.model_validate({"query": "password reset", **extra})


def test_valid_empty_search_result() -> None:
    result = KnowledgeSearchResult(
        query="password reset",
        hits=[],
    )

    assert result.query == "password reset"
    assert result.hits == []


def test_search_result_query_normalization() -> None:
    result = KnowledgeSearchResult(
        query="  password reset  ",
        hits=[],
    )

    assert result.query == "password reset"


@pytest.mark.parametrize(
    "query",
    ["", "   ", "\n\t", "a" * 2001, None, True, 123, b"query"],
)
def test_invalid_search_result_query(query: object) -> None:
    with pytest.raises(ValidationError):
        KnowledgeSearchResult.model_validate(
            {
                "query": query,
                "hits": [],
            }
        )


@pytest.mark.parametrize(
    "hits",
    [None, "invalid", 123, True, {}, [None], [123], [{}]],
)
def test_invalid_search_result_hits(hits: object) -> None:
    with pytest.raises(ValidationError):
        KnowledgeSearchResult.model_validate(
            {
                "query": "password reset",
                "hits": hits,
            }
        )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": "password reset"},
        {"hits": []},
    ],
)
def test_missing_search_result_fields(
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        KnowledgeSearchResult.model_validate(payload)


def test_search_result_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        KnowledgeSearchResult.model_validate(
            {
                "query": "password reset",
                "hits": [],
                "confirmed": True,
            }
        )


def test_search_result_serialization() -> None:
    result = KnowledgeSearchResult(
        query="refund policy",
        hits=[],
    )

    assert result.model_dump() == {
        "query": "refund policy",
        "hits": [],
    }
