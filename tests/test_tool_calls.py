from typing import cast
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from supportops.services.retrieval import RetrievalService
from supportops.tools.calls import (
    CREATE_SUPPORT_TICKET_NAME,
    MAX_TOOL_ARGUMENT_BYTES,
    execute_search_call,
    parse_search_args,
    search_definition,
    ticket_definition,
    validate_search_call,
    validate_ticket_call,
)
from supportops.tools.exceptions import (
    ToolExecutionError,
    ToolValidationError,
    UnknownToolError,
)
from supportops.tools.knowledge_search import KnowledgeSearchTool
from supportops.tools.models import (
    CreateSupportTicketArgs,
    KnowledgeSearchArgs,
    ToolCall,
)


@pytest.fixture
def retrieval() -> Mock:
    mock = Mock(spec=RetrievalService)
    mock.retrieve.return_value = []
    return mock


@pytest.fixture
def tool(retrieval: Mock) -> KnowledgeSearchTool:
    return KnowledgeSearchTool(
        retrieval_service=cast(RetrievalService, retrieval),
        top_k=3,
    )


def make_call(
    raw: str,
    name: str = "search_knowledge_base",
    call_id: str = "call_1",
) -> ToolCall:
    return ToolCall(call_id=call_id, name=name, arguments=raw)


def make_sized_arguments(size: int) -> str:
    raw = '{"query":"再設定"}'
    return raw + " " * (size - len(raw.encode("utf-8")))


def test_search_definition(tool: KnowledgeSearchTool) -> None:
    definition = search_definition(tool)
    schema = KnowledgeSearchArgs.model_json_schema()

    assert definition["type"] == "function"
    assert definition["name"] == tool.name
    assert definition["strict"] is True
    assert definition["parameters"] == schema

    assert schema["additionalProperties"] is False
    assert schema["required"] == ["query"]
    assert set(schema["properties"]) == {"query"}


def test_validate_without_execution(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    call = make_call('{"query":"  パスワード再設定  "}')

    args = validate_search_call(call, tool)

    assert args == KnowledgeSearchArgs(query="パスワード再設定")
    retrieval.retrieve.assert_not_called()


def test_execute_search_call(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    call = make_call('{"query":"refund"}', call_id="call_123")

    output = execute_search_call(call, tool)

    assert output.call_id == "call_123"
    assert output.result.query == "refund"
    assert output.result.hits == []

    retrieval.retrieve.assert_called_once_with(query="refund", top_k=3)


def test_wrong_call_type(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    with pytest.raises(TypeError):
        execute_search_call(cast(ToolCall, {}), tool)

    retrieval.retrieve.assert_not_called()


def test_unknown_tool_rejected_before_parsing(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    call = make_call("{broken", name="SEARCH_KNOWLEDGE_BASE")

    with pytest.raises(UnknownToolError):
        execute_search_call(call, tool)

    retrieval.retrieve.assert_not_called()


@pytest.mark.parametrize(
    "raw",
    [
        "{broken",
        "[]",
        "{}",
        '{"query":"private","top_k":2}',
        '{"query":"first","query":"second"}',
    ],
    ids=[
        "malformed-json",
        "non-object",
        "missing-query",
        "forbidden-parameter",
        "duplicate-key",
    ],
)
def test_invalid_arguments(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
    raw: str,
) -> None:
    with pytest.raises(ToolValidationError) as error:
        execute_search_call(make_call(raw), tool)

    assert error.value.__cause__ is not None
    assert "private" not in str(error.value)
    retrieval.retrieve.assert_not_called()


def test_query_length_validation_preserved() -> None:
    raw = '{"query":"' + "a" * 2001 + '"}'

    with pytest.raises(ToolValidationError) as error:
        parse_search_args(raw)

    assert isinstance(error.value.__cause__, ValidationError)


def test_arguments_at_byte_limit() -> None:
    raw = make_sized_arguments(MAX_TOOL_ARGUMENT_BYTES)

    assert len(raw.encode("utf-8")) == MAX_TOOL_ARGUMENT_BYTES
    assert parse_search_args(raw).query == "再設定"


def test_oversized_arguments_rejected_before_parsing(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    raw = make_sized_arguments(MAX_TOOL_ARGUMENT_BYTES + 1)

    assert len(raw) < MAX_TOOL_ARGUMENT_BYTES
    assert len(raw.encode("utf-8")) == MAX_TOOL_ARGUMENT_BYTES + 1

    with (
        patch("supportops.tools.calls.json.loads") as loads,
        patch.object(tool, "execute") as execute,
        pytest.raises(ToolValidationError) as error,
    ):
        execute_search_call(make_call(raw), tool)

    assert "再設定" not in str(error.value)

    loads.assert_not_called()
    execute.assert_not_called()
    retrieval.retrieve.assert_not_called()


def test_invalid_unicode_arguments() -> None:
    with pytest.raises(ToolValidationError) as error:
        parse_search_args('{"query":"\ud800"}')

    assert isinstance(error.value.__cause__, UnicodeEncodeError)


def test_recursion_error_translation() -> None:
    original = RecursionError("Maximum recursion depth exceeded")

    with (
        patch("supportops.tools.calls.json.loads", side_effect=original),
        pytest.raises(ToolValidationError) as error,
    ):
        parse_search_args('{"query":"refund"}')

    assert error.value.__cause__ is original


@pytest.mark.parametrize(
    "error",
    [
        ToolExecutionError("Search failed"),
        ValueError("Unexpected error"),
    ],
)
def test_execution_errors_propagate(
    tool: KnowledgeSearchTool,
    error: Exception,
) -> None:
    with (
        patch.object(tool, "execute", side_effect=error),
        pytest.raises(type(error)) as exc_info,
    ):
        execute_search_call(make_call('{"query":"refund"}'), tool)

    assert exc_info.value is error


def test_ticket_definition() -> None:
    definition = ticket_definition()
    schema = CreateSupportTicketArgs.model_json_schema()

    assert definition["type"] == "function"
    assert definition["name"] == "create_support_ticket"
    assert definition["strict"] is True
    assert definition["parameters"] == schema

    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"title", "description"}
    assert set(schema["properties"]) == {"title", "description"}


def test_validate_ticket_call() -> None:
    call = make_call(
        raw=('{"title":"  Account recovery  ","description":"  I lost access to my email.  "}'),
        name=CREATE_SUPPORT_TICKET_NAME,
    )

    args = validate_ticket_call(call)

    assert args == CreateSupportTicketArgs(
        title="Account recovery",
        description="I lost access to my email.",
    )


@pytest.mark.parametrize(
    "raw",
    [
        '{"title":"   ","description":"Account issue"}',
        '{"title":"Account issue"}',
        '{"title":"Help","description":"Issue","confirmed":true}',
        '{"title":"Help","description":"Issue","user_id":"another_user"}',
    ],
    ids=[
        "blank-title",
        "missing-description",
        "injected-confirmation",
        "injected-user-id",
    ],
)
def test_invalid_ticket_arguments(raw: str) -> None:
    call = make_call(
        raw=raw,
        name=CREATE_SUPPORT_TICKET_NAME,
    )

    with pytest.raises(ToolValidationError):
        validate_ticket_call(call)


def test_ticket_call_rejects_wrong_tool_before_parsing() -> None:
    call = make_call(
        raw="{invalid-json",
        name="search_knowledge_base",
    )

    with pytest.raises(UnknownToolError):
        validate_ticket_call(call)
