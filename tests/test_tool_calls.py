import json
from typing import cast
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from supportops.embeddings.provider import EmbeddingProvider
from supportops.ingestion.models import Chunk
from supportops.services.exceptions import RetrievalError
from supportops.services.retrieval import RetrievalService
from supportops.storage.models import SearchHit
from supportops.storage.protocols import VectorSearchStore
from supportops.tools.calls import (
    MAX_TOOL_ARGUMENT_BYTES,
    ToolValidationError,
    UnknownToolError,
    execute_search_call,
    parse_search_args,
    search_definition,
)
from supportops.tools.exceptions import ToolExecutionError
from supportops.tools.knowledge_search import KnowledgeSearchTool
from supportops.tools.models import KnowledgeSearchArgs, ToolCall


@pytest.fixture
def retrieval() -> Mock:
    service = Mock(spec=RetrievalService)
    service.retrieve.return_value = []
    return service


@pytest.fixture
def tool(retrieval: Mock) -> KnowledgeSearchTool:
    return KnowledgeSearchTool(cast(RetrievalService, retrieval), top_k=3, max_distance=0.4)


def make_call(raw: str, name: str = "search_knowledge_base", call_id: str = "call_1") -> ToolCall:
    return ToolCall(call_id=call_id, name=name, arguments=raw)


def test_definition(tool: KnowledgeSearchTool, retrieval: Mock) -> None:
    definition = search_definition(tool)
    assert definition["type"] == "function"
    assert definition["name"] == "search_knowledge_base" == tool.name
    assert definition["strict"] is True
    assert isinstance(definition["description"], str) and definition["description"].strip()
    schema = KnowledgeSearchArgs.model_json_schema()
    assert definition["parameters"] == schema
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["query"]
    assert set(schema["properties"]) == {"query"}
    assert schema["properties"]["query"]["type"] == "string"
    assert json.loads(json.dumps(definition)) == definition
    retrieval.retrieve.assert_not_called()


@pytest.mark.parametrize(
    "query", ["refund", "再設定", "a" * 2000], ids=["ascii", "unicode", "limit"]
)
def test_query(tool: KnowledgeSearchTool, retrieval: Mock, query: str) -> None:
    raw = json.dumps({"query": f"  {query}  "}, ensure_ascii=False)
    call = make_call(raw)
    output = execute_search_call(call, tool)
    assert output.call_id == call.call_id
    assert output.result.query == query
    assert output.result.hits == []
    assert call.arguments == raw
    retrieval.retrieve.assert_called_once_with(query=query, top_k=3)


@pytest.mark.parametrize("name", ["unknown", "SEARCH_KNOWLEDGE_BASE", "search_knowledge_base_2"])
@pytest.mark.parametrize("raw", ['{"query":"x"}', "{broken"])
def test_unknown_name_first(
    tool: KnowledgeSearchTool, retrieval: Mock, name: str, raw: str
) -> None:
    with pytest.raises(UnknownToolError):
        execute_search_call(make_call(raw, name), tool)
    retrieval.retrieve.assert_not_called()


@pytest.mark.parametrize(
    "raw",
    [
        "{broken",
        "[]",
        "null",
        "42",
        '"text"',
        "true",
        "{}",
        '{"query":null}',
        '{"query":true}',
        '{"query":1}',
        '{"query":[]}',
        '{"query":{}}',
        '{"query":""}',
        '{"query":"  "}',
        '{"query":"x","top_k":2}',
        '{"query":"x","confirmed":true}',
        '{"query":"x","query":"y"}',
        '{"query":"x"} trailing',
        pytest.param(json.dumps({"query": "a" * 2001}), id="too-long"),
    ],
)
def test_invalid_arguments(tool: KnowledgeSearchTool, retrieval: Mock, raw: str) -> None:
    with pytest.raises(ToolValidationError) as error:
        execute_search_call(make_call(raw), tool)
    assert error.value.__cause__ is not None
    retrieval.retrieve.assert_not_called()


def test_error_chain() -> None:
    with pytest.raises(ToolValidationError) as error:
        parse_search_args('{"query":"private","top_k":2}')
    assert isinstance(error.value.__cause__, ValidationError)
    assert "private" not in str(error.value)


def test_wrong_call_type(tool: KnowledgeSearchTool, retrieval: Mock) -> None:
    with pytest.raises(TypeError):
        execute_search_call(cast(ToolCall, {}), tool)
    retrieval.retrieve.assert_not_called()


def test_filter_and_call_ids(tool: KnowledgeSearchTool, retrieval: Mock) -> None:
    chunk = Chunk(
        chunk_id="a.md::0",
        document_id="a.md",
        title="A",
        source="a.md",
        category="general",
        file_type="md",
        content="hello",
        chunk_index=0,
        start_char=0,
        end_char=5,
    )
    near = SearchHit(chunk=chunk, distance=0.4)
    far = SearchHit(
        chunk=chunk.model_copy(update={"chunk_id": "a.md::1", "chunk_index": 1}), distance=0.41
    )
    retrieval.retrieve.side_effect = [[near, far], []]
    first = execute_search_call(make_call('{"query":"one"}', call_id="A"), tool)
    second = execute_search_call(make_call('{"query":"two"}', call_id="B"), tool)
    assert (first.call_id, first.result.query, first.result.hits) == ("A", "one", [near])
    assert (second.call_id, second.result.query, second.result.hits) == ("B", "two", [])
    assert retrieval.retrieve.call_count == 2


def test_execution_error(tool: KnowledgeSearchTool, retrieval: Mock) -> None:
    original = RetrievalError("private")
    retrieval.retrieve.side_effect = original
    with pytest.raises(ToolExecutionError) as error:
        execute_search_call(make_call('{"query":"refund"}'), tool)
    assert error.value.__cause__ is original
    retrieval.retrieve.assert_called_once()


def test_programming_error(tool: KnowledgeSearchTool, retrieval: Mock) -> None:
    original = ValueError("unexpected")
    retrieval.retrieve.side_effect = original
    with pytest.raises(ValueError) as error:
        execute_search_call(make_call('{"query":"refund"}'), tool)
    assert error.value is original


def make_sized_arguments(size: int, query: str = "refund") -> str:
    raw = json.dumps({"query": query}, ensure_ascii=False)
    padding_size = size - len(raw.encode("utf-8"))

    if padding_size < 0:
        raise ValueError("Requested size is smaller than the JSON payload")

    return raw + " " * padding_size


def test_tool_argument_size_limit() -> None:
    assert MAX_TOOL_ARGUMENT_BYTES == 32 * 1024


@pytest.mark.parametrize(
    "size",
    [
        MAX_TOOL_ARGUMENT_BYTES - 1,
        MAX_TOOL_ARGUMENT_BYTES,
    ],
    ids=["below-limit", "exact-limit"],
)
@pytest.mark.parametrize(
    "query",
    ["refund", "パスワード再設定"],
    ids=["ascii", "japanese"],
)
def test_arguments_within_size_limit(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
    size: int,
    query: str,
) -> None:
    raw = make_sized_arguments(size, query)

    assert len(raw.encode("utf-8")) == size

    call = make_call(raw, call_id="call_boundary")
    result = execute_search_call(call, tool)

    assert result.call_id == "call_boundary"
    assert result.result.query == query
    assert result.result.hits == []
    assert call.arguments == raw

    retrieval.retrieve.assert_called_once_with(
        query=query,
        top_k=3,
    )


@pytest.mark.parametrize(
    "query",
    ["refund", "パスワード再設定"],
    ids=["ascii", "japanese"],
)
def test_arguments_one_byte_over_limit(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
    query: str,
) -> None:
    raw = make_sized_arguments(MAX_TOOL_ARGUMENT_BYTES + 1, query)

    assert len(raw.encode("utf-8")) == MAX_TOOL_ARGUMENT_BYTES + 1

    call = make_call(raw)

    with (
        patch("supportops.tools.calls.json.loads") as loads_mock,
        patch.object(KnowledgeSearchArgs, "model_validate") as validate_mock,
        pytest.raises(
            ToolValidationError,
            match="Tool arguments exceed the maximum allowed size",
        ),
    ):
        execute_search_call(call, tool)

    loads_mock.assert_not_called()
    validate_mock.assert_not_called()
    retrieval.retrieve.assert_not_called()


def test_multibyte_arguments_exceed_byte_limit(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    raw = json.dumps(
        {"query": "あ" * 11000},
        ensure_ascii=False,
    )

    assert len(raw) < MAX_TOOL_ARGUMENT_BYTES
    assert len(raw.encode("utf-8")) > MAX_TOOL_ARGUMENT_BYTES

    call = make_call(raw)

    with (
        patch("supportops.tools.calls.json.loads") as loads_mock,
        pytest.raises(
            ToolValidationError,
            match="Tool arguments exceed the maximum allowed size",
        ),
    ):
        execute_search_call(call, tool)

    loads_mock.assert_not_called()
    retrieval.retrieve.assert_not_called()


def test_oversized_malformed_json_rejected_before_parsing(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    raw = "{broken" + "x" * MAX_TOOL_ARGUMENT_BYTES

    with (
        patch("supportops.tools.calls.json.loads") as loads_mock,
        pytest.raises(
            ToolValidationError,
            match="Tool arguments exceed the maximum allowed size",
        ),
    ):
        execute_search_call(make_call(raw), tool)

    loads_mock.assert_not_called()
    retrieval.retrieve.assert_not_called()


def test_oversized_arguments_do_not_expose_payload() -> None:
    raw = json.dumps({"query": "private-test-content" + "x" * MAX_TOOL_ARGUMENT_BYTES})

    with pytest.raises(ToolValidationError) as error:
        parse_search_args(raw)

    assert str(error.value) == "Tool arguments exceed the maximum allowed size"
    assert "private-test-content" not in str(error.value)


def test_invalid_unicode_arguments(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    raw = '{"query":"\ud800"}'

    with (
        patch("supportops.tools.calls.json.loads") as loads_mock,
        pytest.raises(
            ToolValidationError,
            match="Invalid knowledge search arguments",
        ) as error,
    ):
        execute_search_call(make_call(raw), tool)

    assert isinstance(error.value.__cause__, UnicodeEncodeError)

    loads_mock.assert_not_called()
    retrieval.retrieve.assert_not_called()


def test_unknown_tool_rejected_before_argument_validation(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    raw = make_sized_arguments(MAX_TOOL_ARGUMENT_BYTES + 1)
    call = make_call(raw, name="unknown_tool")

    with (
        patch("supportops.tools.calls.parse_search_args") as parse_mock,
        patch("supportops.tools.calls.json.loads") as loads_mock,
        pytest.raises(UnknownToolError),
    ):
        execute_search_call(call, tool)

    parse_mock.assert_not_called()
    loads_mock.assert_not_called()
    retrieval.retrieve.assert_not_called()


def test_size_limit_does_not_bypass_query_length_validation() -> None:
    raw = make_sized_arguments(
        MAX_TOOL_ARGUMENT_BYTES,
        query="a" * 2001,
    )

    assert len(raw.encode("utf-8")) == MAX_TOOL_ARGUMENT_BYTES

    with pytest.raises(
        ToolValidationError,
        match="Invalid knowledge search arguments",
    ) as error:
        parse_search_args(raw)

    assert isinstance(error.value.__cause__, ValidationError)


def test_duplicate_keys_rejected_at_size_limit() -> None:
    raw = '{"query":"first","query":"second"}'
    raw += " " * (MAX_TOOL_ARGUMENT_BYTES - len(raw.encode("utf-8")))

    assert len(raw.encode("utf-8")) == MAX_TOOL_ARGUMENT_BYTES

    with pytest.raises(ToolValidationError) as error:
        parse_search_args(raw)

    assert isinstance(error.value.__cause__, ValueError)
    assert str(error.value.__cause__) == "Duplicate JSON key"


def test_recursion_error_preserves_original_cause(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    original_error = RecursionError("Maximum recursion depth exceeded")

    with (
        patch(
            "supportops.tools.calls.json.loads",
            side_effect=original_error,
        ) as loads_mock,
        pytest.raises(ToolValidationError) as error,
    ):
        execute_search_call(make_call('{"query":"refund"}'), tool)

    assert error.value.__cause__ is original_error

    loads_mock.assert_called_once()
    retrieval.retrieve.assert_not_called()


def test_oversized_arguments_stop_before_retrieval_and_vector_search() -> None:
    provider = Mock(spec=EmbeddingProvider)
    provider.model = "test-embedding-model"
    provider.dimensions = 3

    store = Mock(spec=VectorSearchStore)
    store.embedding_model = "test-embedding-model"
    store.dimensions = 3

    retrieval_service = RetrievalService(
        provider=provider,
        store=store,
    )

    tool = KnowledgeSearchTool(
        retrieval_service=retrieval_service,
        top_k=3,
        max_distance=0.4,
    )

    raw = make_sized_arguments(MAX_TOOL_ARGUMENT_BYTES + 1)
    call = make_call(raw)

    with (
        patch("supportops.tools.calls.json.loads") as loads_mock,
        patch.object(
            KnowledgeSearchArgs,
            "model_validate",
        ) as validate_mock,
        patch.object(
            tool,
            "execute",
            wraps=tool.execute,
        ) as execute_mock,
        patch.object(
            retrieval_service,
            "retrieve",
            wraps=retrieval_service.retrieve,
        ) as retrieve_mock,
        pytest.raises(
            ToolValidationError,
            match="Tool arguments exceed the maximum allowed size",
        ),
    ):
        execute_search_call(call, tool)

    loads_mock.assert_not_called()
    validate_mock.assert_not_called()
    execute_mock.assert_not_called()
    retrieve_mock.assert_not_called()
    provider.embed_text.assert_not_called()
    store.query.assert_not_called()
