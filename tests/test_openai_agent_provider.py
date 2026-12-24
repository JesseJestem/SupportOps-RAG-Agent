import json
from copy import deepcopy
from typing import cast
from unittest.mock import Mock

import httpx2
import pytest
from openai import APIError, APITimeoutError, OpenAI, RateLimitError
from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
    ResponseInputParam,
    ResponseOutputItem,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
    ResponseReasoningItem,
    ResponseUsage,
)
from pydantic import ValidationError

from supportops.agents.models import AgentFinalAnswer, AgentToolOutput, AgentToolRequest
from supportops.agents.openai_provider import OpenAIAgentProvider
from supportops.agents.provider import AgentProvider
from supportops.llm.exceptions import (
    LLMIncompleteResponseError,
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
)
from supportops.llm.models import GeneratedAnswer, ReasoningEffort, TokenUsage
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


# Response parsing helpers


def make_agent_response(
    output: list[ResponseOutputItem],
    *,
    status: str = "completed",
    usage: ResponseUsage | None = None,
) -> Response:
    return Response.model_construct(
        id="resp_123",
        model=TEST_MODEL,
        status=status,
        output=output,
        usage=usage,
        incomplete_details=None,
    )


def make_agent_message() -> ResponseOutputMessage:
    content = ResponseOutputText.model_construct(
        type="output_text",
        text=json.dumps(
            {
                "answer": "Reset your password in settings. [Source 1]",
                "status": "answered",
            }
        ),
        annotations=[],
    )

    return ResponseOutputMessage.model_construct(
        id="msg_123",
        type="message",
        role="assistant",
        status="completed",
        content=[content],
    )


def make_agent_function_call(
    *,
    name: str = "search_knowledge_base",
    call_id: str = "call_123",
    arguments: str = '{"query":"password reset"}',
    status: str | None = "completed",
) -> ResponseFunctionToolCall:
    return ResponseFunctionToolCall.model_construct(
        id="fc_123",
        type="function_call",
        name=name,
        call_id=call_id,
        arguments=arguments,
        status=status,
    )


def make_agent_reasoning() -> ResponseReasoningItem:
    return ResponseReasoningItem.model_construct(
        id="rs_123",
        type="reasoning",
        summary=[],
        encrypted_content="encrypted-test-content",
    )


def make_agent_usage() -> ResponseUsage:
    return ResponseUsage.model_construct(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
    )


# Public start method


@pytest.mark.parametrize("with_reasoning", [False, True])
def test_start_returns_final_answer(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
    with_reasoning: bool,
) -> None:
    output: list[ResponseOutputItem] = []

    if with_reasoning:
        output.append(make_agent_reasoning())

    output.append(make_agent_message())

    client.responses.create.return_value = make_agent_response(
        output,
        usage=make_agent_usage(),
    )

    agent_provider: AgentProvider = provider
    step = agent_provider.start(prompt)

    assert isinstance(step, AgentFinalAnswer)
    assert step.kind == "final_answer"
    assert step.result.answer == "Reset your password in settings. [Source 1]"
    assert step.result.status == "answered"
    assert step.result.model == TEST_MODEL
    assert step.result.response_id == "resp_123"
    assert step.result.usage == TokenUsage(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
    )

    client.responses.create.assert_called_once()

    kwargs = client.responses.create.call_args.kwargs

    assert kwargs["input"] == [
        {
            "role": "developer",
            "content": prompt.developer_message,
        },
        {
            "role": "user",
            "content": prompt.user_message,
        },
    ]


@pytest.mark.parametrize("with_reasoning", [False, True])
def test_start_returns_tool_request(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
    with_reasoning: bool,
) -> None:
    output: list[ResponseOutputItem] = []

    if with_reasoning:
        output.append(make_agent_reasoning())

    output.append(make_agent_function_call())

    client.responses.create.return_value = make_agent_response(
        output,
        usage=make_agent_usage(),
    )

    step = provider.start(prompt)

    assert isinstance(step, AgentToolRequest)
    assert step.kind == "tool_call"
    assert step.call.call_id == "call_123"
    assert step.call.name == "search_knowledge_base"
    assert step.call.arguments == '{"query":"password reset"}'

    assert step.response_id == "resp_123"
    assert step.model == TEST_MODEL
    assert step.usage == TokenUsage(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
    )

    client.responses.create.assert_called_once()


def test_start_rejects_invalid_prompt_before_sdk_call(
    provider: OpenAIAgentProvider,
    client: Mock,
) -> None:
    with pytest.raises(TypeError, match="PromptResult"):
        provider.start(cast(PromptResult, None))

    client.responses.create.assert_not_called()


# Output combinations


@pytest.mark.parametrize(
    "output",
    [
        [],
        [make_agent_reasoning()],
        [make_agent_message(), make_agent_message()],
        [make_agent_function_call(), make_agent_function_call()],
        [make_agent_message(), make_agent_function_call()],
        [make_agent_function_call(), make_agent_message()],
        [cast(ResponseOutputItem, Mock(type="unknown"))],
    ],
    ids=[
        "empty",
        "reasoning-only",
        "two-messages",
        "two-function-calls",
        "message-and-function",
        "function-and-message",
        "unknown-output",
    ],
)
def test_invalid_agent_output_combinations(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
    output: list[ResponseOutputItem],
) -> None:
    client.responses.create.return_value = make_agent_response(output)

    with pytest.raises(LLMResponseError):
        provider.start(prompt)

    client.responses.create.assert_called_once()


@pytest.mark.parametrize(
    ("status", "expected_error"),
    [
        ("incomplete", LLMIncompleteResponseError),
        ("failed", LLMResponseError),
        ("in_progress", LLMResponseError),
    ],
)
def test_invalid_agent_response_status(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
    status: str,
    expected_error: type[LLMResponseError],
) -> None:
    client.responses.create.return_value = make_agent_response(
        [make_agent_function_call()],
        status=status,
    )

    with pytest.raises(expected_error) as error:
        provider.start(prompt)

    assert type(error.value) is expected_error


def test_agent_refusal(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
) -> None:
    refusal = ResponseOutputRefusal.model_construct(
        type="refusal",
        refusal="Cannot answer.",
    )

    message = ResponseOutputMessage.model_construct(
        id="msg_refusal",
        type="message",
        role="assistant",
        status="completed",
        content=[refusal],
    )

    client.responses.create.return_value = make_agent_response([message])

    with pytest.raises(LLMRefusalError):
        provider.start(prompt)


# Function call validation


def test_unknown_function_name(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
) -> None:
    client.responses.create.return_value = make_agent_response(
        [make_agent_function_call(name="create_support_ticket")]
    )

    with pytest.raises(LLMResponseError, match="Unexpected tool name"):
        provider.start(prompt)


@pytest.mark.parametrize("status", ["incomplete", "in_progress"])
def test_unfinished_function_call(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
    status: str,
) -> None:
    client.responses.create.return_value = make_agent_response(
        [make_agent_function_call(status=status)]
    )

    with pytest.raises(LLMResponseError, match="Function call is not completed"):
        provider.start(prompt)


def test_function_call_without_status_or_usage(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
) -> None:
    client.responses.create.return_value = make_agent_response(
        [make_agent_function_call(status=None)]
    )

    step = provider.start(prompt)

    assert isinstance(step, AgentToolRequest)
    assert step.usage is None
    assert step.call.call_id == "call_123"


def test_invalid_function_call_preserves_validation_error(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
) -> None:
    client.responses.create.return_value = make_agent_response(
        [make_agent_function_call(call_id=" ")]
    )

    with pytest.raises(LLMResponseError) as error:
        provider.start(prompt)

    assert isinstance(error.value.__cause__, ValidationError)


@pytest.mark.parametrize("field", ["id", "model"])
def test_invalid_tool_request_metadata(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
    field: str,
) -> None:
    response = make_agent_response([make_agent_function_call()])

    client.responses.create.return_value = response.model_copy(update={field: " "})

    with pytest.raises(LLMResponseError) as error:
        provider.start(prompt)

    assert isinstance(error.value.__cause__, ValidationError)


def test_tool_request_rejects_invalid_usage(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
) -> None:
    usage = ResponseUsage.model_construct(
        input_tokens=100,
        output_tokens=20,
        total_tokens=999,
    )

    client.responses.create.return_value = make_agent_response(
        [make_agent_function_call()],
        usage=usage,
    )

    with pytest.raises(LLMResponseError) as error:
        provider.start(prompt)

    assert isinstance(error.value.__cause__, ValidationError)


def test_function_arguments_are_not_parsed(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
) -> None:
    raw = "{invalid-json"

    client.responses.create.return_value = make_agent_response(
        [make_agent_function_call(arguments=raw)]
    )

    step = provider.start(prompt)

    assert isinstance(step, AgentToolRequest)
    assert step.call.arguments == raw

    client.responses.create.assert_called_once()


# Continuation state


def test_continuation_preserves_history_and_identifiers(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
) -> None:
    reasoning = make_agent_reasoning()
    function_call = make_agent_function_call()

    client.responses.create.return_value = make_agent_response([reasoning, function_call])

    step = provider.start(prompt)

    assert isinstance(step, AgentToolRequest)

    history = json.loads(step.continuation)

    assert history == [
        {
            "role": "developer",
            "content": prompt.developer_message,
        },
        {
            "role": "user",
            "content": prompt.user_message,
        },
        reasoning.model_dump(mode="json", exclude_none=True),
        function_call.model_dump(mode="json", exclude_none=True),
    ]

    assert history[2]["encrypted_content"] == "encrypted-test-content"
    assert history[3]["id"] == "fc_123"
    assert history[3]["call_id"] == "call_123"
    assert history[3]["arguments"] == function_call.arguments


def test_continuation_handles_dictionary_and_sdk_inputs(
    provider: OpenAIAgentProvider,
    input_items: ResponseInputParam,
) -> None:
    reasoning = make_agent_reasoning()
    function_call = make_agent_function_call()

    mixed_input = cast(
        ResponseInputParam,
        [*input_items, reasoning],
    )

    original = deepcopy(mixed_input)

    response = make_agent_response([function_call])

    serialized = provider._serialize_continuation(
        mixed_input,
        response,
    )

    restored = json.loads(serialized)

    assert restored == [
        *input_items,
        reasoning.model_dump(mode="json", exclude_none=True),
        function_call.model_dump(mode="json", exclude_none=True),
    ]

    assert mixed_input == original


def test_continuation_is_independent_between_requests(
    provider: OpenAIAgentProvider,
    client: Mock,
) -> None:
    first_prompt = PromptResult(
        developer_message="Use the knowledge base.",
        user_message="Question A",
    )

    second_prompt = PromptResult(
        developer_message="Use the knowledge base.",
        user_message="Question B",
    )

    client.responses.create.side_effect = [
        make_agent_response([make_agent_function_call(call_id="call_A")]),
        make_agent_response([make_agent_function_call(call_id="call_B")]),
    ]

    first = provider.start(first_prompt)
    second = provider.start(second_prompt)

    assert isinstance(first, AgentToolRequest)
    assert isinstance(second, AgentToolRequest)

    first_history = json.loads(first.continuation)
    second_history = json.loads(second.continuation)

    assert first_history[1]["content"] == "Question A"
    assert second_history[1]["content"] == "Question B"

    assert first_history[-1]["call_id"] == "call_A"
    assert second_history[-1]["call_id"] == "call_B"

    assert "Question B" not in first.continuation
    assert "Question A" not in second.continuation

    assert client.responses.create.call_count == 2


# Public continue_with_tool_output method


@pytest.fixture
def tool_request(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
) -> AgentToolRequest:
    client.responses.create.return_value = make_agent_response(
        [
            make_agent_reasoning(),
            make_agent_function_call(),
        ]
    )

    step = provider.start(prompt)

    assert isinstance(step, AgentToolRequest)

    client.responses.create.reset_mock()

    return step


@pytest.fixture
def tool_output(tool_request: AgentToolRequest) -> AgentToolOutput:
    return AgentToolOutput(
        call_id=tool_request.call.call_id,
        output=json.dumps(
            {
                "hits": [
                    {
                        "source": "password-reset.md",
                        "text": "Reset your password in settings.",
                    }
                ]
            }
        ),
    )


def test_continue_returns_final_answer(
    provider: OpenAIAgentProvider,
    client: Mock,
    tool_request: AgentToolRequest,
    tool_output: AgentToolOutput,
) -> None:
    client.responses.create.return_value = make_agent_response(
        [make_agent_message()],
        usage=make_agent_usage(),
    )

    step = provider.continue_with_tool_output(tool_request, tool_output)

    assert isinstance(step, AgentFinalAnswer)
    assert step.kind == "final_answer"
    assert step.result.answer == "Reset your password in settings. [Source 1]"
    assert step.result.status == "answered"
    assert step.result.model == TEST_MODEL
    assert step.result.response_id == "resp_123"
    assert step.result.usage == TokenUsage(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
    )

    client.responses.create.assert_called_once()


def test_continue_preserves_history(
    provider: OpenAIAgentProvider,
    client: Mock,
    tool_request: AgentToolRequest,
    tool_output: AgentToolOutput,
) -> None:
    original_history = json.loads(tool_request.continuation)

    client.responses.create.return_value = make_agent_response([make_agent_message()])

    provider.continue_with_tool_output(tool_request, tool_output)

    client.responses.create.assert_called_once()

    kwargs = client.responses.create.call_args.kwargs

    assert kwargs["input"] == [
        *original_history,
        {
            "type": "function_call_output",
            "call_id": tool_output.call_id,
            "output": tool_output.output,
        },
    ]

    assert kwargs["store"] is False
    assert "previous_response_id" not in kwargs

    assert json.loads(tool_request.continuation) == original_history


def test_continue_rejects_mismatched_call_id(
    provider: OpenAIAgentProvider,
    client: Mock,
    tool_request: AgentToolRequest,
) -> None:
    output = AgentToolOutput(
        call_id="call_wrong",
        output="Search results",
    )

    with pytest.raises(ValueError, match="Tool call ID mismatch"):
        provider.continue_with_tool_output(tool_request, output)

    client.responses.create.assert_not_called()


@pytest.mark.parametrize(
    "continuation",
    [
        "{invalid-json",
        "null",
        "{}",
        "[]",
        "[1, 2, 3]",
        '[{"role": "developer", "content": "Instructions"}]',
    ],
    ids=[
        "malformed-json",
        "null",
        "dictionary",
        "empty-list",
        "non-dictionary-items",
        "incomplete-history",
    ],
)
def test_continue_rejects_invalid_continuation(
    provider: OpenAIAgentProvider,
    client: Mock,
    tool_request: AgentToolRequest,
    tool_output: AgentToolOutput,
    continuation: str,
) -> None:
    invalid_request = tool_request.model_copy(update={"continuation": continuation})

    with pytest.raises(LLMResponseError, match="Invalid continuation"):
        provider.continue_with_tool_output(invalid_request, tool_output)

    client.responses.create.assert_not_called()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("call_id", "call_modified"),
        ("name", "create_support_ticket"),
        ("arguments", '{"query":"different query"}'),
    ],
)
def test_continue_rejects_modified_tool_request(
    provider: OpenAIAgentProvider,
    client: Mock,
    tool_request: AgentToolRequest,
    field: str,
    value: str,
) -> None:
    modified_call = tool_request.call.model_copy(update={field: value})

    modified_request = tool_request.model_copy(update={"call": modified_call})

    output = AgentToolOutput(
        call_id=modified_call.call_id,
        output="Search results",
    )

    with pytest.raises(
        LLMResponseError,
        match="Continuation does not match tool request",
    ):
        provider.continue_with_tool_output(modified_request, output)

    client.responses.create.assert_not_called()


def test_continue_rejects_missing_function_call(
    provider: OpenAIAgentProvider,
    client: Mock,
    tool_request: AgentToolRequest,
    tool_output: AgentToolOutput,
) -> None:
    history = json.loads(tool_request.continuation)

    history.pop()

    invalid_request = tool_request.model_copy(update={"continuation": json.dumps(history)})

    with pytest.raises(LLMResponseError, match="Invalid continuation"):
        provider.continue_with_tool_output(invalid_request, tool_output)

    client.responses.create.assert_not_called()


def test_continue_rejects_consecutive_function_calls(
    provider: OpenAIAgentProvider,
    client: Mock,
    tool_request: AgentToolRequest,
    tool_output: AgentToolOutput,
) -> None:
    history = json.loads(tool_request.continuation)

    another_call = make_agent_function_call(call_id="call_456")

    history.append(another_call.model_dump(mode="json", exclude_none=True))

    invalid_request = tool_request.model_copy(update={"continuation": json.dumps(history)})

    with pytest.raises(LLMResponseError, match="Invalid continuation"):
        provider.continue_with_tool_output(invalid_request, tool_output)

    client.responses.create.assert_not_called()


def test_continue_rejects_mismatched_historical_output(
    provider: OpenAIAgentProvider,
    client: Mock,
    tool_request: AgentToolRequest,
    tool_output: AgentToolOutput,
) -> None:
    history = json.loads(tool_request.continuation)

    previous_call = make_agent_function_call(call_id="call_previous")

    history[2:2] = [
        previous_call.model_dump(mode="json", exclude_none=True),
        {
            "type": "function_call_output",
            "call_id": "call_wrong",
            "output": "Previous search results",
        },
    ]

    invalid_request = tool_request.model_copy(update={"continuation": json.dumps(history)})

    with pytest.raises(LLMResponseError, match="Invalid continuation"):
        provider.continue_with_tool_output(invalid_request, tool_output)

    client.responses.create.assert_not_called()


def test_continue_returns_another_tool_request(
    provider: OpenAIAgentProvider,
    client: Mock,
    tool_request: AgentToolRequest,
    tool_output: AgentToolOutput,
) -> None:
    second_call = make_agent_function_call(
        call_id="call_456",
        arguments='{"query":"account recovery"}',
    ).model_copy(update={"id": "fc_456"})

    client.responses.create.return_value = make_agent_response(
        [second_call],
        usage=make_agent_usage(),
    ).model_copy(update={"id": "resp_456"})

    step = provider.continue_with_tool_output(tool_request, tool_output)

    assert isinstance(step, AgentToolRequest)
    assert step.kind == "tool_call"
    assert step.call.call_id == "call_456"
    assert step.call.name == "search_knowledge_base"
    assert step.call.arguments == '{"query":"account recovery"}'
    assert step.response_id == "resp_456"

    history = json.loads(step.continuation)

    assert history == [
        *json.loads(tool_request.continuation),
        {
            "type": "function_call_output",
            "call_id": tool_output.call_id,
            "output": tool_output.output,
        },
        second_call.model_dump(mode="json", exclude_none=True),
    ]

    client.responses.create.assert_called_once()


def test_continue_supports_multiple_tool_rounds(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
) -> None:
    first_call = make_agent_function_call(call_id="call_123")

    second_call = make_agent_function_call(
        call_id="call_456",
        arguments='{"query":"account recovery"}',
    ).model_copy(update={"id": "fc_456"})

    client.responses.create.side_effect = [
        make_agent_response([make_agent_reasoning(), first_call]),
        make_agent_response([second_call]).model_copy(update={"id": "resp_456"}),
        make_agent_response([make_agent_message()]).model_copy(update={"id": "resp_789"}),
    ]

    first_step = provider.start(prompt)

    assert isinstance(first_step, AgentToolRequest)

    first_output = AgentToolOutput(
        call_id=first_step.call.call_id,
        output="First search results",
    )

    second_step = provider.continue_with_tool_output(
        first_step,
        first_output,
    )

    assert isinstance(second_step, AgentToolRequest)

    second_output = AgentToolOutput(
        call_id=second_step.call.call_id,
        output="Second search results",
    )

    final_step = provider.continue_with_tool_output(
        second_step,
        second_output,
    )

    assert isinstance(final_step, AgentFinalAnswer)
    assert final_step.result.status == "answered"
    assert final_step.result.response_id == "resp_789"

    assert client.responses.create.call_count == 3

    final_input = client.responses.create.call_args_list[2].kwargs["input"]

    assert final_input == [
        *json.loads(second_step.continuation),
        {
            "type": "function_call_output",
            "call_id": second_output.call_id,
            "output": second_output.output,
        },
    ]
