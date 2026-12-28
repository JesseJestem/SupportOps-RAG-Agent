import pytest
from pydantic import ValidationError

from supportops.tools.models import (
    KnowledgeSearchArgs,
    KnowledgeSearchResult,
    ToolCall,
)


@pytest.fixture
def payload() -> dict[str, object]:
    return {
        "call_id": "call_123",
        "name": "search_knowledge_base",
        "arguments": '{"query":"password reset"}',
    }


def test_tool_call_preserves_raw_input(
    payload: dict[str, object],
) -> None:
    payload["name"] = "unknown_tool"
    payload["arguments"] = "  {broken 日本語\n"

    call = ToolCall.model_validate(payload)

    assert call.model_dump() == payload


@pytest.mark.parametrize(
    "field,value",
    [
        ("call_id", ""),
        ("call_id", " call_123"),
        ("name", "search "),
        ("arguments", "   "),
        ("arguments", b"{}"),
        ("confirmed", True),
    ],
)
def test_invalid_tool_call(
    payload: dict[str, object],
    field: str,
    value: object,
) -> None:
    payload[field] = value

    with pytest.raises(ValidationError) as exc_info:
        ToolCall.model_validate(payload)

    assert exc_info.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("a", "a"),
        ("\u3000password  reset\n", "password  reset"),
        (" " + "あ" * 2000 + " ", "あ" * 2000),
    ],
    ids=["minimum", "normalization", "maximum-after-strip"],
)
def test_valid_search_query(raw: str, expected: str) -> None:
    assert KnowledgeSearchArgs(query=raw).query == expected


@pytest.mark.parametrize(
    "data,field",
    [
        ({}, "query"),
        ({"query": "\u3000"}, "query"),
        ({"query": "a" * 2001}, "query"),
        ({"query": b"query"}, "query"),
        ({"query": "reset", "top_k": 5}, "top_k"),
        ({"query": "reset", "confirmed": True}, "confirmed"),
    ],
    ids=[
        "missing-query",
        "blank-query",
        "too-long",
        "invalid-type",
        "forbidden-top-k",
        "forbidden-confirmation",
    ],
)
def test_invalid_search_arguments(
    data: dict[str, object],
    field: str,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        KnowledgeSearchArgs.model_validate(data)

    assert exc_info.value.errors()[0]["loc"] == (field,)


def test_empty_search_result() -> None:
    result = KnowledgeSearchResult(query="  password reset  ", hits=[])

    assert result.query == "password reset"
    assert result.hits == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("query", "   "),
        ("hits", None),
        ("hits", [{}]),
        ("confirmed", True),
    ],
)
def test_invalid_search_result(field: str, value: object) -> None:
    data: dict[str, object] = {
        "query": "password reset",
        "hits": [],
    }
    data[field] = value

    with pytest.raises(ValidationError) as exc_info:
        KnowledgeSearchResult.model_validate(data)

    assert exc_info.value.errors()[0]["loc"][0] == field
