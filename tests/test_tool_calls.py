import json
from typing import cast
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from supportops.ingestion.models import Chunk
from supportops.services.exceptions import RetrievalError
from supportops.services.retrieval import RetrievalService
from supportops.storage.models import SearchHit
from supportops.tools.calls import (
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
