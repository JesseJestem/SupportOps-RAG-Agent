from copy import deepcopy
from typing import cast
from unittest.mock import Mock

import httpx2
import pytest
from openai import APIError, APITimeoutError, OpenAI, RateLimitError
from openai.types.responses import Response, ResponseInputParam

from supportops.agents.openai_provider import OpenAIAgentProvider
from supportops.llm.exceptions import LLMRequestError
from supportops.llm.models import GeneratedAnswer, ReasoningEffort
from supportops.prompts.models import PromptResult
from supportops.services.retrieval import RetrievalService
from supportops.tools.calls import search_definition
from supportops.tools.knowledge_search import KnowledgeSearchTool

TEST_MODEL = "test-model"


@pytest.fixture
def client() -> Mock:
    mock_client = Mock(spec=OpenAI)
    mock_client.responses = Mock()
    return mock_client


@pytest.fixture
def definition() -> dict[str, object]:
    retrieval = Mock(spec=RetrievalService)
    tool = KnowledgeSearchTool(retrieval_service=retrieval)
    return search_definition(tool)


@pytest.fixture
def provider(
    client: Mock,
    definition: dict[str, object],
) -> OpenAIAgentProvider:
    return OpenAIAgentProvider(
        client=client,
        model=TEST_MODEL,
        reasoning_effort="low",
        tool_definition=definition,
        max_output_tokens=1024,
    )


@pytest.fixture
def prompt() -> PromptResult:
    return PromptResult(
        developer_message="Use the knowledge base.",
        user_message="パスワードを再設定するには？",
    )


@pytest.fixture
def input_items() -> ResponseInputParam:
    return [
        {
            "role": "developer",
            "content": "Use the knowledge base.",
        },
        {
            "role": "user",
            "content": "How can I reset my password?",
        },
    ]


# Constructor


def test_constructor(
    client: Mock,
    definition: dict[str, object],
) -> None:
    agent = OpenAIAgentProvider(
        client=client,
        model="  test-model  ",
        reasoning_effort="none",
        tool_definition=definition,
    )

    assert agent._client is client
    assert agent._model == TEST_MODEL
    assert agent._reasoning_effort == "none"
    assert agent._max_output_tokens == 512
    assert agent._tool_definition == definition

    client.responses.create.assert_not_called()


@pytest.mark.parametrize(
    ("field", "value", "expected_error"),
    [
        ("model", "", ValueError),
        ("model", "   ", ValueError),
        ("model", None, TypeError),
        ("reasoning_effort", "high", ValueError),
        ("reasoning_effort", None, TypeError),
        ("max_output_tokens", 0, ValueError),
        ("max_output_tokens", -1, ValueError),
        ("max_output_tokens", True, TypeError),
        ("max_output_tokens", 1.5, TypeError),
        ("tool_definition", None, TypeError),
    ],
)
def test_invalid_constructor_arguments(
    client: Mock,
    definition: dict[str, object],
    field: str,
    value: object,
    expected_error: type[Exception],
) -> None:
    arguments: dict[str, object] = {
        "model": TEST_MODEL,
        "reasoning_effort": "none",
        "tool_definition": definition,
        "max_output_tokens": 512,
    }

    arguments[field] = value

    with pytest.raises(expected_error, match=field):
        OpenAIAgentProvider(
            client=client,
            model=cast(str, arguments["model"]),
            reasoning_effort=cast(
                ReasoningEffort,
                arguments["reasoning_effort"],
            ),
            tool_definition=cast(
                dict[str, object],
                arguments["tool_definition"],
            ),
            max_output_tokens=cast(int, arguments["max_output_tokens"]),
        )

    client.responses.create.assert_not_called()


@pytest.mark.parametrize(
    ("field", "value", "expected_error"),
    [
        ("type", "invalid", ValueError),
        ("type", 123, TypeError),
        ("name", "", ValueError),
        ("name", " search ", ValueError),
        ("name", None, TypeError),
        ("parameters", [], TypeError),
        ("description", 123, TypeError),
        ("description", None, TypeError),
        ("strict", False, ValueError),
        ("strict", 1, TypeError),
    ],
)
def test_invalid_tool_definition_fields(
    client: Mock,
    definition: dict[str, object],
    field: str,
    value: object,
    expected_error: type[Exception],
) -> None:
    definition[field] = value

    with pytest.raises(expected_error, match=field):
        OpenAIAgentProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort="none",
            tool_definition=definition,
        )

    client.responses.create.assert_not_called()


@pytest.mark.parametrize("field", ["type", "name", "parameters", "strict"])
def test_missing_tool_definition_field(
    client: Mock,
    definition: dict[str, object],
    field: str,
) -> None:
    del definition[field]

    with pytest.raises(ValueError, match=field):
        OpenAIAgentProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort="none",
            tool_definition=definition,
        )


def test_tool_definition_is_deep_copied(
    client: Mock,
    definition: dict[str, object],
) -> None:
    original = deepcopy(definition)

    agent = OpenAIAgentProvider(
        client=client,
        model=TEST_MODEL,
        reasoning_effort="none",
        tool_definition=definition,
    )

    assert definition == original

    parameters = cast(dict[str, object], definition["parameters"])
    properties = cast(dict[str, object], parameters["properties"])

    definition["name"] = "changed_name"
    properties.clear()

    assert agent._tool_definition == original
    assert agent._tool_definition is not definition


def test_provider_has_no_conversation_state(
    provider: OpenAIAgentProvider,
) -> None:
    forbidden_attributes = {
        "_history",
        "_current_user",
        "_current_request",
        "_previous_response",
        "_tool_results",
    }

    assert forbidden_attributes.isdisjoint(vars(provider))


# Tool definition


def test_build_tool_definition(
    client: Mock,
    definition: dict[str, object],
) -> None:
    definition["internal_config"] = {"debug": True}
    original = deepcopy(definition)

    agent = OpenAIAgentProvider(
        client=client,
        model=TEST_MODEL,
        reasoning_effort="none",
        tool_definition=definition,
    )

    result = agent._build_tool_definition()

    assert result == {
        "type": "function",
        "name": "search_knowledge_base",
        "description": definition["description"],
        "parameters": definition["parameters"],
        "strict": True,
    }

    assert result["strict"] is True
    assert "internal_config" not in result
    assert definition == original

    client.responses.create.assert_not_called()


def test_tool_definition_without_description(
    client: Mock,
    definition: dict[str, object],
) -> None:
    del definition["description"]

    agent = OpenAIAgentProvider(
        client=client,
        model=TEST_MODEL,
        reasoning_effort="none",
        tool_definition=definition,
    )

    result = agent._build_tool_definition()

    assert "description" not in result
    assert result["parameters"] == definition["parameters"]
    assert result["strict"] is True


def test_built_tool_definition_is_independent(
    provider: OpenAIAgentProvider,
) -> None:
    first = provider._build_tool_definition()
    second = provider._build_tool_definition()

    assert first == second
    assert first is not second

    parameters = first["parameters"]
    assert parameters is not None

    parameters.clear()

    assert second["parameters"] != {}
    assert provider._build_tool_definition() == second


# Initial input


def test_build_initial_input(
    provider: OpenAIAgentProvider,
    prompt: PromptResult,
    client: Mock,
) -> None:
    original = prompt.model_dump()

    result = provider._build_initial_input(prompt)

    assert result == [
        {
            "role": "developer",
            "content": prompt.developer_message,
        },
        {
            "role": "user",
            "content": prompt.user_message,
        },
    ]

    assert prompt.model_dump() == original

    client.responses.create.assert_not_called()


def test_initial_input_is_independent(
    provider: OpenAIAgentProvider,
    prompt: PromptResult,
) -> None:
    first = provider._build_initial_input(prompt)
    second = provider._build_initial_input(prompt)

    assert first == second
    assert first is not second
    assert first[0] is not second[0]
    assert first[1] is not second[1]

    first.clear()

    assert len(second) == 2


@pytest.mark.parametrize("value", [None, "prompt", {}])
def test_invalid_prompt_type(
    provider: OpenAIAgentProvider,
    value: object,
) -> None:
    with pytest.raises(TypeError, match="PromptResult"):
        provider._build_initial_input(cast(PromptResult, value))


# Responses API request


def test_create_response_request_contract(
    provider: OpenAIAgentProvider,
    client: Mock,
    definition: dict[str, object],
    input_items: ResponseInputParam,
) -> None:
    original = deepcopy(input_items)

    response = Response.model_construct(
        id="resp_test",
        model=TEST_MODEL,
        status="completed",
        output=[],
    )

    client.responses.create.return_value = response

    result = provider._create_response(input_items)

    client.responses.create.assert_called_once_with(
        model=TEST_MODEL,
        input=original,
        tools=[
            {
                "type": "function",
                "name": definition["name"],
                "description": definition["description"],
                "parameters": definition["parameters"],
                "strict": True,
            }
        ],
        tool_choice="auto",
        parallel_tool_calls=False,
        max_output_tokens=1024,
        reasoning={"effort": "low"},
        store=False,
        text={
            "format": {
                "type": "json_schema",
                "name": "support_answer",
                "strict": True,
                "schema": GeneratedAnswer.model_json_schema(),
            },
        },
    )

    assert result is response
    assert input_items == original


def test_create_response_returns_unprocessed_response(
    provider: OpenAIAgentProvider,
    client: Mock,
    input_items: ResponseInputParam,
) -> None:
    response = Response.model_construct(
        id="resp_incomplete",
        model=TEST_MODEL,
        status="incomplete",
        output=[],
    )

    client.responses.create.return_value = response

    result = provider._create_response(input_items)

    assert result is response
    client.responses.create.assert_called_once()


def test_create_response_accepts_tool_output(
    provider: OpenAIAgentProvider,
    client: Mock,
) -> None:
    items: ResponseInputParam = [
        {
            "role": "user",
            "content": "How can I reset my password?",
        },
        {
            "type": "function_call",
            "name": "search_knowledge_base",
            "call_id": "call_123",
            "arguments": '{"query":"password reset"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call_123",
            "output": '{"results":[]}',
        },
    ]

    original = deepcopy(items)

    response = Response.model_construct(
        id="resp_continued",
        model=TEST_MODEL,
        status="completed",
        output=[],
    )

    client.responses.create.return_value = response

    result = provider._create_response(items)

    client.responses.create.assert_called_once()

    assert client.responses.create.call_args.kwargs["input"] == original
    assert items == original
    assert result is response


# Error handling


@pytest.mark.parametrize(
    "error_name",
    ["api_error", "timeout", "rate_limit"],
)
def test_create_response_wraps_sdk_errors(
    provider: OpenAIAgentProvider,
    client: Mock,
    input_items: ResponseInputParam,
    error_name: str,
) -> None:
    request = httpx2.Request(
        "POST",
        "https://api.openai.com/v1/responses",
    )

    original_error: APIError

    if error_name == "timeout":
        original_error = APITimeoutError(request=request)

    elif error_name == "rate_limit":
        original_error = RateLimitError(
            "Rate limit exceeded",
            response=httpx2.Response(429, request=request),
            body=None,
        )

    else:
        original_error = APIError(
            "private-test-error",
            request=request,
            body=None,
        )

    client.responses.create.side_effect = original_error

    with pytest.raises(LLMRequestError) as error:
        provider._create_response(input_items)

    assert str(error.value) == "LLM request failed"
    assert error.value.__cause__ is original_error

    client.responses.create.assert_called_once()


@pytest.mark.parametrize(
    "original_error",
    [
        RuntimeError("Unexpected runtime error"),
        AttributeError("Unexpected attribute error"),
        TypeError("Unexpected type error"),
    ],
)
def test_create_response_preserves_programming_errors(
    provider: OpenAIAgentProvider,
    client: Mock,
    input_items: ResponseInputParam,
    original_error: Exception,
) -> None:
    client.responses.create.side_effect = original_error

    with pytest.raises(type(original_error)) as error:
        provider._create_response(input_items)

    assert error.value is original_error
    client.responses.create.assert_called_once()
