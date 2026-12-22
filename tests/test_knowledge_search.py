from typing import cast
from unittest.mock import Mock

import pytest

from supportops.ingestion.models import Chunk
from supportops.services.exceptions import RetrievalError
from supportops.services.retrieval import RetrievalService
from supportops.storage.models import SearchHit
from supportops.tools.exceptions import ToolError, ToolExecutionError
from supportops.tools.knowledge_search import KnowledgeSearchTool
from supportops.tools.models import KnowledgeSearchArgs, KnowledgeSearchResult


@pytest.fixture
def retrieval_service() -> Mock:
    service = Mock(spec=RetrievalService)
    service.retrieve.return_value = []
    return service


@pytest.fixture
def tool(retrieval_service: Mock) -> KnowledgeSearchTool:
    return KnowledgeSearchTool(
        retrieval_service=cast(RetrievalService, retrieval_service),
    )


def make_hit(
    index: int,
    distance: float,
    source: str = "account/password_reset.md",
) -> SearchHit:
    content = f"Password reset instructions {index}"

    chunk = Chunk(
        chunk_id=f"{source}::{index}",
        document_id=source,
        title="Password Reset",
        source=source,
        category=source.split("/")[0],
        file_type="md",
        content=content,
        chunk_index=index,
        start_char=0,
        end_char=len(content),
    )

    return SearchHit(
        chunk=chunk,
        distance=distance,
    )


def test_tool_name(tool: KnowledgeSearchTool) -> None:
    assert tool.name == "search_knowledge_base"


def test_tool_initialization_does_not_execute_retrieval(
    retrieval_service: Mock,
) -> None:
    KnowledgeSearchTool(
        retrieval_service=cast(RetrievalService, retrieval_service),
    )

    retrieval_service.retrieve.assert_not_called()


@pytest.mark.parametrize("top_k", [1, 5, 20])
def test_valid_top_k(
    retrieval_service: Mock,
    top_k: int,
) -> None:
    tool = KnowledgeSearchTool(
        retrieval_service=cast(RetrievalService, retrieval_service),
        top_k=top_k,
    )

    tool.execute(KnowledgeSearchArgs(query="Hello"))

    retrieval_service.retrieve.assert_called_once_with(
        query="Hello",
        top_k=top_k,
    )


@pytest.mark.parametrize("top_k", [-1, 0, 21, 100])
def test_invalid_top_k_value(
    retrieval_service: Mock,
    top_k: int,
) -> None:
    with pytest.raises(ValueError):
        KnowledgeSearchTool(
            retrieval_service=cast(RetrievalService, retrieval_service),
            top_k=top_k,
        )

    retrieval_service.retrieve.assert_not_called()


@pytest.mark.parametrize(
    "top_k",
    [True, False, 1.5, "5", None, [], {}],
)
def test_invalid_top_k_type(
    retrieval_service: Mock,
    top_k: object,
) -> None:
    with pytest.raises(TypeError):
        KnowledgeSearchTool(
            retrieval_service=cast(RetrievalService, retrieval_service),
            top_k=cast(int, top_k),
        )

    retrieval_service.retrieve.assert_not_called()


@pytest.mark.parametrize("distance", [0, 0.0, 0.6, 1.0, 2.0])
def test_valid_max_distance(
    retrieval_service: Mock,
    distance: float,
) -> None:
    tool = KnowledgeSearchTool(
        retrieval_service=cast(RetrievalService, retrieval_service),
        max_distance=distance,
    )

    result = tool.execute(KnowledgeSearchArgs(query="Hello"))

    assert result.hits == []


@pytest.mark.parametrize(
    "distance",
    [-0.1, 2.1, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_max_distance_value(
    retrieval_service: Mock,
    distance: float,
) -> None:
    with pytest.raises(ValueError):
        KnowledgeSearchTool(
            retrieval_service=cast(RetrievalService, retrieval_service),
            max_distance=distance,
        )

    retrieval_service.retrieve.assert_not_called()


@pytest.mark.parametrize(
    "distance",
    [True, False, "0.6", None, [], {}],
)
def test_invalid_max_distance_type(
    retrieval_service: Mock,
    distance: object,
) -> None:
    with pytest.raises(TypeError):
        KnowledgeSearchTool(
            retrieval_service=cast(RetrievalService, retrieval_service),
            max_distance=cast(float, distance),
        )

    retrieval_service.retrieve.assert_not_called()


def test_successful_search(
    tool: KnowledgeSearchTool,
    retrieval_service: Mock,
) -> None:
    first = make_hit(0, 0.1)
    second = make_hit(1, 0.2)

    retrieval_service.retrieve.return_value = [first, second]

    args = KnowledgeSearchArgs(query="password reset")

    result = tool.execute(args)

    assert isinstance(result, KnowledgeSearchResult)
    assert result.query == "password reset"
    assert result.hits == [first, second]

    retrieval_service.retrieve.assert_called_once_with(
        query="password reset",
        top_k=5,
    )


def test_normalized_query_passed_to_retrieval(
    tool: KnowledgeSearchTool,
    retrieval_service: Mock,
) -> None:
    args = KnowledgeSearchArgs(query="   password reset   ")

    result = tool.execute(args)

    assert result.query == "password reset"

    retrieval_service.retrieve.assert_called_once_with(
        query="password reset",
        top_k=5,
    )


def test_unicode_query(
    tool: KnowledgeSearchTool,
    retrieval_service: Mock,
) -> None:
    query = "パスワードを変更したい"

    result = tool.execute(KnowledgeSearchArgs(query=query))

    assert result.query == query

    retrieval_service.retrieve.assert_called_once_with(
        query=query,
        top_k=5,
    )


def test_empty_retrieval_result(
    tool: KnowledgeSearchTool,
    retrieval_service: Mock,
) -> None:
    retrieval_service.retrieve.return_value = []

    result = tool.execute(KnowledgeSearchArgs(query="unknown"))

    assert result.query == "unknown"
    assert result.hits == []

    retrieval_service.retrieve.assert_called_once()


def test_relevance_filtering(
    tool: KnowledgeSearchTool,
    retrieval_service: Mock,
) -> None:
    first = make_hit(0, 0.2)
    second = make_hit(1, 0.6)
    third = make_hit(2, 0.61)
    fourth = make_hit(3, 0.9)

    retrieval_service.retrieve.return_value = [
        first,
        second,
        third,
        fourth,
    ]

    result = tool.execute(KnowledgeSearchArgs(query="password reset"))

    assert result.hits == [first, second]


def test_all_hits_filtered_out(
    tool: KnowledgeSearchTool,
    retrieval_service: Mock,
) -> None:
    retrieval_service.retrieve.return_value = [
        make_hit(0, 0.7),
        make_hit(1, 0.8),
        make_hit(2, 0.9),
    ]

    result = tool.execute(KnowledgeSearchArgs(query="unknown"))

    assert result.hits == []


def test_custom_distance_threshold(
    retrieval_service: Mock,
) -> None:
    tool = KnowledgeSearchTool(
        retrieval_service=cast(RetrievalService, retrieval_service),
        max_distance=0.3,
    )

    first = make_hit(0, 0.3)
    second = make_hit(1, 0.4)

    retrieval_service.retrieve.return_value = [first, second]

    result = tool.execute(KnowledgeSearchArgs(query="Hello"))

    assert result.hits == [first]


def test_ranking_preserved(
    tool: KnowledgeSearchTool,
    retrieval_service: Mock,
) -> None:
    first = make_hit(0, 0.4)
    second = make_hit(1, 0.1)
    third = make_hit(2, 0.3)

    retrieval_service.retrieve.return_value = [
        first,
        second,
        third,
    ]

    result = tool.execute(KnowledgeSearchArgs(query="Hello"))

    assert result.hits == [first, second, third]


def test_metadata_preserved(
    tool: KnowledgeSearchTool,
    retrieval_service: Mock,
) -> None:
    hit = make_hit(0, 0.15)

    retrieval_service.retrieve.return_value = [hit]

    result = tool.execute(KnowledgeSearchArgs(query="Hello"))

    assert result.hits[0].chunk == hit.chunk
    assert result.hits[0].distance == hit.distance
    assert result.hits[0].chunk.source == "account/password_reset.md"
    assert result.hits[0].chunk.chunk_id == "account/password_reset.md::0"


def test_input_not_mutated(
    tool: KnowledgeSearchTool,
    retrieval_service: Mock,
) -> None:
    hits = [
        make_hit(0, 0.1),
        make_hit(1, 0.9),
    ]

    original_hits = [hit.model_dump() for hit in hits]

    retrieval_service.retrieve.return_value = hits

    args = KnowledgeSearchArgs(query="Hello")
    original_args = args.model_dump()

    tool.execute(args)

    assert args.model_dump() == original_args
    assert [hit.model_dump() for hit in hits] == original_hits


@pytest.mark.parametrize(
    "args",
    [None, "Hello", 123, True, {}, {"query": "Hello"}, []],
)
def test_invalid_execution_arguments(
    tool: KnowledgeSearchTool,
    retrieval_service: Mock,
    args: object,
) -> None:
    with pytest.raises(TypeError):
        tool.execute(cast(KnowledgeSearchArgs, args))

    retrieval_service.retrieve.assert_not_called()


def test_tool_execution_error_inheritance() -> None:
    assert issubclass(ToolExecutionError, ToolError)


def test_retrieval_error_translation(
    tool: KnowledgeSearchTool,
    retrieval_service: Mock,
) -> None:
    original_error = RetrievalError("Private retrieval details")

    retrieval_service.retrieve.side_effect = original_error

    with pytest.raises(ToolExecutionError) as exc_info:
        tool.execute(KnowledgeSearchArgs(query="Hello"))

    assert exc_info.value.__cause__ is original_error

    retrieval_service.retrieve.assert_called_once()


def test_internal_error_details_not_exposed(
    tool: KnowledgeSearchTool,
    retrieval_service: Mock,
) -> None:
    private_message = "Private upstream error details"
    private_query = "Sensitive search query"

    retrieval_service.retrieve.side_effect = RetrievalError(
        private_message,
    )

    with pytest.raises(ToolExecutionError) as exc_info:
        tool.execute(KnowledgeSearchArgs(query=private_query))

    assert private_message not in str(exc_info.value)
    assert private_query not in str(exc_info.value)


def test_unexpected_error_not_hidden(
    tool: KnowledgeSearchTool,
    retrieval_service: Mock,
) -> None:
    original_error = RuntimeError("Programming error")

    retrieval_service.retrieve.side_effect = original_error

    with pytest.raises(RuntimeError) as exc_info:
        tool.execute(KnowledgeSearchArgs(query="Hello"))

    assert exc_info.value is original_error


def test_independent_consecutive_calls(
    tool: KnowledgeSearchTool,
    retrieval_service: Mock,
) -> None:
    first = make_hit(0, 0.1)
    second = make_hit(1, 0.2, "billing/refund_policy.md")

    retrieval_service.retrieve.side_effect = [
        [first],
        [second],
    ]

    first_result = tool.execute(KnowledgeSearchArgs(query="password reset"))

    second_result = tool.execute(KnowledgeSearchArgs(query="refund policy"))

    assert first_result.query == "password reset"
    assert second_result.query == "refund policy"

    assert first_result.hits == [first]
    assert second_result.hits == [second]

    assert retrieval_service.retrieve.call_count == 2


def test_successful_execution_after_failure(
    tool: KnowledgeSearchTool,
    retrieval_service: Mock,
) -> None:
    hit = make_hit(0, 0.1)

    retrieval_service.retrieve.side_effect = [
        RetrievalError("Temporary failure"),
        [hit],
    ]

    with pytest.raises(ToolExecutionError):
        tool.execute(KnowledgeSearchArgs(query="First"))

    result = tool.execute(KnowledgeSearchArgs(query="Second"))

    assert result.query == "Second"
    assert result.hits == [hit]

    assert retrieval_service.retrieve.call_count == 2
