import json
from copy import deepcopy
from typing import cast
from unittest.mock import Mock

import httpx2
import pytest
from openai import APIError, OpenAI
from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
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
from supportops.llm.models import GeneratedAnswer, TokenUsage
from supportops.prompts.models import PromptResult
from supportops.services.retrieval import RetrievalService
from supportops.tools.calls import search_definition, ticket_definition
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
        model=f"  {TEST_MODEL}  ",
        reasoning_effort="low",
        tool_definitions=[definition],
        max_output_tokens=1024,
    )


@pytest.fixture
def prompt() -> PromptResult:
    return PromptResult(
        developer_message="Use the knowledge base.",
        user_message="パスワードを再設定するには？",
    )


def make_response(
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


def make_message() -> ResponseOutputMessage:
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


def make_function_call(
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


def make_reasoning() -> ResponseReasoningItem:
    return ResponseReasoningItem.model_construct(
        id="rs_123",
        type="reasoning",
        summary=[],
        encrypted_content="encrypted-test-content",
    )


def make_usage() -> ResponseUsage:
    return ResponseUsage.model_construct(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
    )


def test_start_request_contract(
    provider: OpenAIAgentProvider,
    client: Mock,
    definition: dict[str, object],
    prompt: PromptResult,
) -> None:
    expected = deepcopy(definition)
    cast(dict[str, object], definition["parameters"]).clear()
    client.responses.create.return_value = make_response([make_message()])

    agent: AgentProvider = provider
    step = agent.start(prompt)

    assert isinstance(step, AgentFinalAnswer)
    assert step.result.answer == "Reset your password in settings. [Source 1]"
    assert step.result.status == "answered"
    client.responses.create.assert_called_once()
    kwargs = client.responses.create.call_args.kwargs
    assert kwargs["input"] == [
        {"role": "developer", "content": prompt.developer_message},
        {"role": "user", "content": prompt.user_message},
    ]
    assert kwargs["model"] == TEST_MODEL
    assert kwargs["tools"] == [expected]
    assert kwargs["tool_choice"] == "auto"
    assert kwargs["parallel_tool_calls"] is False
    assert kwargs["store"] is False
    assert kwargs["max_output_tokens"] == 1024
    assert kwargs["reasoning"] == {"effort": "low"}
    fmt = kwargs["text"]["format"]
    assert fmt["type"] == "json_schema"
    assert fmt["strict"] is True
    assert fmt["schema"] == GeneratedAnswer.model_json_schema()


@pytest.mark.parametrize(
    "change,error",
    [
        ({"strict": False}, ValueError),
        ({"type": "other"}, ValueError),
        ({"name": " "}, ValueError),
        ({"parameters": []}, TypeError),
    ],
)
def test_invalid_tool_definition(
    client: Mock,
    definition: dict[str, object],
    change: dict[str, object],
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        OpenAIAgentProvider(client, TEST_MODEL, "low", [{**definition, **change}])


@pytest.mark.parametrize(
    "model,limit,error",
    [(" ", 512, ValueError), (TEST_MODEL, 0, ValueError), (TEST_MODEL, True, TypeError)],
)
def test_invalid_settings(
    client: Mock,
    definition: dict[str, object],
    model: str,
    limit: int,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        OpenAIAgentProvider(client, model, "low", [definition], max_output_tokens=limit)


def test_invalid_prompt(provider: OpenAIAgentProvider, client: Mock) -> None:
    with pytest.raises(TypeError):
        provider.start(cast(PromptResult, None))
    client.responses.create.assert_not_called()


def test_sdk_error(provider: OpenAIAgentProvider, client: Mock, prompt: PromptResult) -> None:
    request = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    original = APIError("private details", request=request, body=None)
    client.responses.create.side_effect = original

    with pytest.raises(LLMRequestError) as exc:
        provider.start(prompt)

    assert exc.value.__cause__ is original
    assert "private details" not in str(exc.value)


def test_unexpected_error(
    provider: OpenAIAgentProvider, client: Mock, prompt: PromptResult
) -> None:
    original = RuntimeError("Unexpected error")
    client.responses.create.side_effect = original
    with pytest.raises(RuntimeError) as exc:
        provider.start(prompt)
    assert exc.value is original


@pytest.mark.parametrize(
    "output",
    [
        [make_reasoning()],
        [make_message(), make_function_call()],
        [make_function_call(), make_function_call()],
        [cast(ResponseOutputItem, Mock(type="unknown"))],
        [make_function_call(name="unknown")],
        [make_function_call(status="in_progress")],
    ],
    ids=["no-decision", "mixed", "parallel", "unsupported", "unknown-tool", "unfinished"],
)
def test_invalid_decision(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
    output: list[ResponseOutputItem],
) -> None:
    client.responses.create.return_value = make_response(output)
    with pytest.raises(LLMResponseError):
        provider.start(prompt)


@pytest.mark.parametrize(
    "status,error",
    [("incomplete", LLMIncompleteResponseError), ("failed", LLMResponseError)],
)
def test_response_status(
    provider: OpenAIAgentProvider,
    client: Mock,
    prompt: PromptResult,
    status: str,
    error: type[Exception],
) -> None:
    client.responses.create.return_value = make_response([make_message()], status=status)
    with pytest.raises(error) as exc:
        provider.start(prompt)
    assert type(exc.value) is error


def test_refusal(provider: OpenAIAgentProvider, client: Mock, prompt: PromptResult) -> None:
    refusal = ResponseOutputRefusal.model_construct(type="refusal", refusal="Cannot answer.")
    message = make_message().model_copy(update={"content": [refusal]})
    client.responses.create.return_value = make_response([message])
    with pytest.raises(LLMRefusalError):
        provider.start(prompt)


def test_raw_arguments(provider: OpenAIAgentProvider, client: Mock, prompt: PromptResult) -> None:
    raw = "  {invalid json  "
    call = make_function_call(arguments=raw, status=None)
    client.responses.create.return_value = make_response([call])

    step = provider.start(prompt)

    assert isinstance(step, AgentToolRequest)
    assert step.call.arguments == raw
    assert step.usage is None


@pytest.mark.parametrize(
    "response",
    [
        make_response([make_function_call(call_id=" ")]),
        make_response([make_function_call()]).model_copy(update={"id": " "}),
        make_response(
            [make_function_call()], usage=make_usage().model_copy(update={"total_tokens": 999})
        ),
    ],
    ids=["call-id", "response-id", "invalid-usage"],
)
def test_invalid_tool_request(
    provider: OpenAIAgentProvider, client: Mock, prompt: PromptResult, response: Response
) -> None:
    client.responses.create.return_value = response
    with pytest.raises(LLMResponseError) as exc:
        provider.start(prompt)
    assert isinstance(exc.value.__cause__, ValidationError)


def make_output(call_id: str) -> AgentToolOutput:
    return AgentToolOutput(call_id=call_id, output='{"results":[]}')


def test_multiple_rounds(provider: OpenAIAgentProvider, client: Mock, prompt: PromptResult) -> None:
    reasoning = make_reasoning()
    first = make_function_call(call_id="A")
    second = make_function_call(call_id="B", arguments='{"query":"refund"}').model_copy(
        update={"id": "fc_456"}
    )
    create = client.responses.create
    create.side_effect = [
        make_response([reasoning, first], usage=make_usage()),
        make_response([second]),
        make_response([make_message()]),
    ]

    step = provider.start(prompt)
    assert isinstance(step, AgentToolRequest)
    assert step.call.call_id == "A"
    assert step.model == TEST_MODEL
    assert step.response_id == "resp_123"
    assert step.usage == TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120)

    next_step = provider.continue_with_tool_output(step, make_output("A"))
    assert isinstance(next_step, AgentToolRequest)
    assert next_step.call.call_id == "B"
    final = provider.continue_with_tool_output(next_step, make_output("B"))
    assert isinstance(final, AgentFinalAnswer)
    assert final.result.status == "answered"

    history: list[dict[str, object]] = [
        {"role": "developer", "content": prompt.developer_message},
        {"role": "user", "content": prompt.user_message},
        reasoning.model_dump(mode="json", exclude_none=True),
    ]
    assert create.call_count == 3
    for sent, call in zip(create.call_args_list[1:], [first, second], strict=True):
        history.append(call.model_dump(mode="json", exclude_none=True))
        history.append(
            {
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": make_output(call.call_id).output,
            }
        )
        assert sent.kwargs["input"] == history
        assert sent.kwargs["store"] is False
        assert "previous_response_id" not in sent.kwargs


@pytest.fixture
def pending(provider: OpenAIAgentProvider, client: Mock, prompt: PromptResult) -> AgentToolRequest:
    client.responses.create.return_value = make_response([make_function_call()])
    step = provider.start(prompt)
    assert isinstance(step, AgentToolRequest)
    client.responses.create.reset_mock()
    return step


def test_mismatched_output(
    provider: OpenAIAgentProvider, client: Mock, pending: AgentToolRequest
) -> None:
    with pytest.raises(ValueError):
        provider.continue_with_tool_output(pending, make_output("wrong"))
    client.responses.create.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [{"name": "other"}, {"arguments": "{}"}, {"call_id": "other"}],
)
def test_modified_request(
    provider: OpenAIAgentProvider,
    client: Mock,
    pending: AgentToolRequest,
    change: dict[str, str],
) -> None:
    call = pending.call.model_copy(update=change)
    modified = pending.model_copy(update={"call": call})
    with pytest.raises(LLMResponseError):
        provider.continue_with_tool_output(modified, make_output(call.call_id))
    client.responses.create.assert_not_called()


@pytest.mark.parametrize("case", ["broken-json", "role", "missing", "consecutive", "wrong-id"])
def test_invalid_history(
    provider: OpenAIAgentProvider, client: Mock, pending: AgentToolRequest, case: str
) -> None:
    history = json.loads(pending.continuation)
    if case == "role":
        history[0]["role"] = "user"
    elif case == "missing":
        history.pop()
    elif case == "consecutive":
        history.append(history[-1])
    elif case == "wrong-id":
        history.extend(
            [
                {"type": "function_call_output", "call_id": "wrong", "output": "{}"},
                history[-1],
            ]
        )

    raw = "{broken" if case == "broken-json" else json.dumps(history)
    modified = pending.model_copy(update={"continuation": raw})
    with pytest.raises(LLMResponseError):
        provider.continue_with_tool_output(modified, make_output(pending.call.call_id))
    client.responses.create.assert_not_called()


def test_independent_requests(
    provider: OpenAIAgentProvider, client: Mock, pending: AgentToolRequest
) -> None:
    prompt = PromptResult(developer_message="New instructions", user_message="New question")
    client.responses.create.return_value = make_response([make_message()])
    provider.start(prompt)
    assert client.responses.create.call_args.kwargs["input"] == [
        {"role": "developer", "content": prompt.developer_message},
        {"role": "user", "content": prompt.user_message},
    ]

    provider.continue_with_tool_output(pending, make_output(pending.call.call_id))
    resumed = client.responses.create.call_args.kwargs["input"]
    assert resumed[:-1] == json.loads(pending.continuation)


def test_provider_supports_multiple_tools(
    client: Mock,
    definition: dict[str, object],
    prompt: PromptResult,
) -> None:
    ticket = ticket_definition()

    provider = OpenAIAgentProvider(
        client=client,
        model=TEST_MODEL,
        reasoning_effort="low",
        tool_definitions=[definition, ticket],
    )

    function_call = make_function_call().model_copy(
        update={
            "name": "create_support_ticket",
            "arguments": json.dumps(
                {
                    "title": "Account recovery",
                    "description": "Cannot access account.",
                }
            ),
        }
    )

    client.responses.create.return_value = make_response([function_call])

    step = provider.start(prompt)

    assert isinstance(step, AgentToolRequest)
    assert step.call.name == "create_support_ticket"
    assert step.call.arguments == function_call.arguments

    kwargs = client.responses.create.call_args.kwargs

    assert kwargs["tools"] == [definition, ticket]
    assert kwargs["parallel_tool_calls"] is False


def test_duplicate_tool_names_are_rejected(
    client: Mock,
    definition: dict[str, object],
) -> None:
    duplicate = {
        **definition,
        "description": "Another tool with the same name.",
    }

    with pytest.raises(ValueError, match="Duplicate tool name"):
        OpenAIAgentProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort="low",
            tool_definitions=[definition, duplicate],
        )


def test_empty_tool_definitions_are_rejected(
    client: Mock,
) -> None:
    with pytest.raises(ValueError, match="At least one tool definition"):
        OpenAIAgentProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort="low",
            tool_definitions=[],
        )
