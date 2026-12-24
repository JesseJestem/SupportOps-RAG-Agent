from typing import cast
from unittest.mock import Mock

import pytest

from supportops.ingestion.models import Chunk
from supportops.services.exceptions import RetrievalError
from supportops.services.retrieval import RetrievalService
from supportops.storage.models import SearchHit
from supportops.tools.exceptions import ToolExecutionError
from supportops.tools.knowledge_search import KnowledgeSearchTool
from supportops.tools.models import KnowledgeSearchArgs


@pytest.fixture
def retrieval() -> Mock:
    mock = Mock(spec=RetrievalService)
    mock.retrieve.return_value = []
    return mock


@pytest.fixture
def tool(retrieval: Mock) -> KnowledgeSearchTool:
    return KnowledgeSearchTool(
        retrieval_service=cast(RetrievalService, retrieval),
    )


def make_hit(index: int, distance: float) -> SearchHit:
    source = f"account/document_{index}.md"
    content = f"Document content {index}"

    return SearchHit(
        chunk=Chunk(
            chunk_id=f"{source}::0",
            document_id=source,
            title=f"Document {index}",
            source=source,
            category="account",
            file_type="md",
            content=content,
            chunk_index=0,
            start_char=0,
            end_char=len(content),
        ),
        distance=distance,
    )


def test_tool_initialization(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    assert tool.name == "search_knowledge_base"
    retrieval.retrieve.assert_not_called()


@pytest.mark.parametrize("top_k", [1, 20])
def test_custom_top_k(retrieval: Mock, top_k: int) -> None:
    tool = KnowledgeSearchTool(
        retrieval_service=cast(RetrievalService, retrieval),
        top_k=top_k,
    )

    tool.execute(KnowledgeSearchArgs(query="Hello"))

    retrieval.retrieve.assert_called_once_with(
        query="Hello",
        top_k=top_k,
    )


@pytest.mark.parametrize(
    "top_k,error",
    [
        (0, ValueError),
        (21, ValueError),
        (True, TypeError),
        ("5", TypeError),
    ],
    ids=["below-minimum", "above-maximum", "boolean", "string"],
)
def test_invalid_top_k(
    retrieval: Mock,
    top_k: object,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        KnowledgeSearchTool(
            retrieval_service=cast(RetrievalService, retrieval),
            top_k=cast(int, top_k),
        )


def test_invalid_max_distance(retrieval: Mock) -> None:
    with pytest.raises(ValueError):
        KnowledgeSearchTool(
            retrieval_service=cast(RetrievalService, retrieval),
            max_distance=-0.1,
        )


def test_successful_search(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    hit = make_hit(0, 0.1)
    retrieval.retrieve.return_value = [hit]

    args = KnowledgeSearchArgs(query="  パスワードを変更したい  ")

    result = tool.execute(args)

    assert result.query == "パスワードを変更したい"
    assert result.hits == [hit]

    retrieval.retrieve.assert_called_once_with(
        query="パスワードを変更したい",
        top_k=5,
    )


def test_relevance_filtering_preserves_ranking(retrieval: Mock) -> None:
    tool = KnowledgeSearchTool(
        retrieval_service=cast(RetrievalService, retrieval),
        max_distance=0.3,
    )

    first = make_hit(0, 0.3)
    excluded = make_hit(1, 0.4)
    second = make_hit(2, 0.1)

    hits = [first, excluded, second]
    retrieval.retrieve.return_value = hits

    original = [hit.model_dump() for hit in hits]

    result = tool.execute(KnowledgeSearchArgs(query="Hello"))

    assert result.hits == [first, second]
    assert [hit.model_dump() for hit in hits] == original


@pytest.mark.parametrize(
    "hits",
    [
        [],
        [make_hit(0, 0.61)],
    ],
    ids=["empty-retrieval", "all-filtered-out"],
)
def test_empty_search_result(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
    hits: list[SearchHit],
) -> None:
    retrieval.retrieve.return_value = hits

    result = tool.execute(KnowledgeSearchArgs(query="Unknown"))

    assert result.query == "Unknown"
    assert result.hits == []


def test_reject_unvalidated_arguments(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    args = cast(KnowledgeSearchArgs, {"query": "Hello"})

    with pytest.raises(TypeError):
        tool.execute(args)

    retrieval.retrieve.assert_not_called()


def test_retrieval_error_translation(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    error = RetrievalError("Private upstream details")
    retrieval.retrieve.side_effect = error

    with pytest.raises(ToolExecutionError) as exc_info:
        tool.execute(KnowledgeSearchArgs(query="Sensitive query"))

    assert exc_info.value.__cause__ is error
    assert "Private upstream details" not in str(exc_info.value)
    assert "Sensitive query" not in str(exc_info.value)


def test_unexpected_error_propagates(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    error = RuntimeError("Programming error")
    retrieval.retrieve.side_effect = error

    with pytest.raises(RuntimeError) as exc_info:
        tool.execute(KnowledgeSearchArgs(query="Hello"))

    assert exc_info.value is error


def test_independent_calls_after_failure(
    tool: KnowledgeSearchTool,
    retrieval: Mock,
) -> None:
    first = make_hit(0, 0.1)
    second = make_hit(1, 0.2)

    retrieval.retrieve.side_effect = [
        [first],
        RetrievalError("Temporary failure"),
        [second],
    ]

    initial = tool.execute(KnowledgeSearchArgs(query="Password"))

    with pytest.raises(ToolExecutionError):
        tool.execute(KnowledgeSearchArgs(query="Failed"))

    recovered = tool.execute(KnowledgeSearchArgs(query="Refund"))

    assert initial.query == "Password"
    assert initial.hits == [first]
    assert recovered.query == "Refund"
    assert recovered.hits == [second]