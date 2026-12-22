import json
from collections.abc import Iterator
from typing import cast
from unittest.mock import Mock, patch

import httpx2
import pytest
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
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

from supportops.llm.exceptions import (
    LLMIncompleteResponseError,
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
)
from supportops.llm.models import (
    GeneratedAnswer,
    LLMResult,
    ReasoningEffort,
    TokenUsage,
)
from supportops.llm.openai_provider import OpenAILLMProvider
from supportops.llm.provider import LLMProvider
from supportops.prompts.models import PromptResult

TEST_MODEL = "test-model"
TEST_REASONING: ReasoningEffort = "none"


@pytest.fixture
def mocked_client() -> Iterator[tuple[OpenAI, Mock]]:
    with (
        OpenAI(
            api_key="test-api-key",
            max_retries=0,
        ) as client,
        patch.object(
            client.responses,
            "create",
            autospec=True,
        ) as create_mock,
    ):
        yield client, create_mock


@pytest.fixture
def provider(
    mocked_client: tuple[OpenAI, Mock],
) -> OpenAILLMProvider:
    client, _ = mocked_client

    return OpenAILLMProvider(
        client=client,
        reasoning_effort=TEST_REASONING,
        model=TEST_MODEL,
    )


@pytest.fixture
def prompt() -> PromptResult:
    return PromptResult(
        developer_message="Answer using the provided context.",
        user_message=json.dumps(
            {
                "question": "How can I reset my password?",
                "context": ("[Source 1]\nReset your password in account settings."),
                "allowed_sources": ["Source 1"],
            }
        ),
    )


def make_usage() -> ResponseUsage:
    return ResponseUsage.model_construct(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
    )


def make_message(
    text: str,
    *,
    status: str = "completed",
    role: str = "assistant",
) -> ResponseOutputMessage:
    content = ResponseOutputText.model_construct(
        type="output_text",
        text=text,
        annotations=[],
    )

    return ResponseOutputMessage.model_construct(
        id="msg_test",
        type="message",
        role=role,
        status=status,
        content=[content],
    )


DEFAULT_ANSWER = "You can reset your password from account settings. [Source 1]"

DEFAULT_JSON = json.dumps(
    {
        "answer": DEFAULT_ANSWER,
        "status": "answered",
    }
)


def make_response(
    text: str = DEFAULT_JSON,
    *,
    status: str | None = "completed",
    output: list[ResponseOutputItem] | None = None,
    usage: ResponseUsage | None = None,
) -> Response:
    if output is None:
        output = [make_message(text)]

    return Response.model_construct(
        id="resp_test",
        model="gpt-4o-mini-2024-07-18",
        status=status,
        output=output,
        usage=usage,
        incomplete_details=None,
    )


@pytest.fixture
def valid_response() -> Response:
    return make_response(
        usage=make_usage(),
    )


def test_default_max_output_tokens(
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    valid_response: Response,
) -> None:
    client, create_mock = mocked_client
    create_mock.return_value = valid_response

    provider = OpenAILLMProvider(
        client=client,
        reasoning_effort=TEST_REASONING,
        model=TEST_MODEL,
    )

    assert provider.model == TEST_MODEL

    create_mock.assert_not_called()

    provider.generate(prompt)

    create_mock.assert_called_once()

    assert create_mock.call_args.kwargs["model"] == TEST_MODEL
    assert create_mock.call_args.kwargs["max_output_tokens"] == 512


def test_custom_configuration(
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    valid_response: Response,
) -> None:
    client, create_mock = mocked_client
    create_mock.return_value = valid_response

    provider = OpenAILLMProvider(
        client=client,
        reasoning_effort=TEST_REASONING,
        model="custom-model",
        max_output_tokens=1024,
    )

    assert provider.model == "custom-model"

    create_mock.assert_not_called()

    provider.generate(prompt)

    create_mock.assert_called_once()

    assert create_mock.call_args.kwargs["model"] == "custom-model"
    assert create_mock.call_args.kwargs["max_output_tokens"] == 1024


def test_model_whitespace_normalization(
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    valid_response: Response,
) -> None:
    client, create_mock = mocked_client
    create_mock.return_value = valid_response

    provider = OpenAILLMProvider(
        client=client,
        reasoning_effort=TEST_REASONING,
        model=f"  {TEST_MODEL}  ",
    )

    assert provider.model == TEST_MODEL

    provider.generate(prompt)

    create_mock.assert_called_once()

    assert create_mock.call_args.kwargs["model"] == TEST_MODEL


@pytest.mark.parametrize(
    "model",
    ["", "   ", "\n\t"],
)
def test_invalid_model_value(
    mocked_client: tuple[OpenAI, Mock],
    model: str,
) -> None:
    client, create_mock = mocked_client

    with pytest.raises(ValueError, match="model is empty"):
        OpenAILLMProvider(
            client=client,
            reasoning_effort=TEST_REASONING,
            model=model,
        )

    create_mock.assert_not_called()


@pytest.mark.parametrize(
    "model",
    [None, 123, True],
)
def test_invalid_model_type(
    mocked_client: tuple[OpenAI, Mock],
    model: object,
) -> None:
    client, create_mock = mocked_client

    with pytest.raises(TypeError, match="model must be a string"):
        OpenAILLMProvider(
            client=client,
            reasoning_effort=TEST_REASONING,
            model=cast(str, model),
        )

    create_mock.assert_not_called()


@pytest.mark.parametrize(
    "max_output_tokens",
    [0, -1],
)
def test_invalid_output_budget_value(
    mocked_client: tuple[OpenAI, Mock],
    max_output_tokens: int,
) -> None:
    client, create_mock = mocked_client

    with pytest.raises(ValueError, match="max_output_tokens"):
        OpenAILLMProvider(
            client=client,
            reasoning_effort=TEST_REASONING,
            model=TEST_MODEL,
            max_output_tokens=max_output_tokens,
        )

    create_mock.assert_not_called()


@pytest.mark.parametrize(
    "max_output_tokens",
    [True, False, 1.5, "512", None],
)
def test_invalid_output_budget_type(
    mocked_client: tuple[OpenAI, Mock],
    max_output_tokens: object,
) -> None:
    client, create_mock = mocked_client

    with pytest.raises(TypeError, match="max_output_tokens"):
        OpenAILLMProvider(
            client=client,
            reasoning_effort=TEST_REASONING,
            model=TEST_MODEL,
            max_output_tokens=cast(
                int,
                max_output_tokens,
            ),
        )

    create_mock.assert_not_called()


@pytest.mark.parametrize(
    "invalid_prompt",
    [None, {}, "Prompt text", 123],
)
def test_invalid_prompt_type(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    invalid_prompt: object,
) -> None:
    _, create_mock = mocked_client

    with pytest.raises(TypeError):
        provider.generate(cast(PromptResult, invalid_prompt))

    create_mock.assert_not_called()


def test_responses_api_request_contract(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    valid_response: Response,
) -> None:
    _, create_mock = mocked_client
    create_mock.return_value = valid_response

    provider.generate(prompt)

    create_mock.assert_called_once_with(
        model=TEST_MODEL,
        input=[
            {
                "role": "developer",
                "content": prompt.developer_message,
            },
            {
                "role": "user",
                "content": prompt.user_message,
            },
        ],
        max_output_tokens=512,
        reasoning={"effort": TEST_REASONING},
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


def test_successful_generation(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    valid_response: Response,
) -> None:
    _, create_mock = mocked_client
    create_mock.return_value = valid_response

    result = provider.generate(prompt)

    assert isinstance(result, LLMResult)

    assert result.answer == DEFAULT_ANSWER
    assert result.status == "answered"
    assert result.model == "gpt-4o-mini-2024-07-18"
    assert result.response_id == "resp_test"

    assert result.usage == TokenUsage(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
    )

    create_mock.assert_called_once()


def test_response_without_usage(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
) -> None:
    _, create_mock = mocked_client

    create_mock.return_value = make_response(
        usage=None,
    )

    result = provider.generate(prompt)

    assert result.answer == DEFAULT_ANSWER
    assert result.status == "answered"
    assert result.usage is None


@pytest.mark.parametrize(
    ("answer", "status"),
    [
        (
            "パスワードは設定画面で変更できます。[Source 1]",
            "answered",
        ),
        (
            "Пароль можна змінити в налаштуваннях. [Source 1]",
            "answered",
        ),
        (
            "First claim. [Source 1]\nSecond claim. [Source 2]",
            "answered",
        ),
        (
            "  Original answer with whitespace. [Source 1]\n",
            "answered",
        ),
        (
            "I do not have enough information.",
            "abstained",
        ),
    ],
)
def test_generated_answer_preserved(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    answer: str,
    status: str,
) -> None:
    _, create_mock = mocked_client

    create_mock.return_value = make_response(
        json.dumps(
            {
                "answer": answer,
                "status": status,
            },
            ensure_ascii=False,
        )
    )

    result = provider.generate(prompt)

    assert result.answer == answer
    assert result.status == status


def test_reasoning_item_is_ignored(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
) -> None:
    _, create_mock = mocked_client

    reasoning = ResponseReasoningItem.model_construct(
        id="rs_test",
        type="reasoning",
        summary=[],
    )

    create_mock.return_value = make_response(
        output=[
            reasoning,
            make_message(DEFAULT_JSON),
        ],
    )

    result = provider.generate(prompt)

    assert result.answer == DEFAULT_ANSWER
    assert result.status == "answered"


def test_openai_provider_satisfies_protocol(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    valid_response: Response,
) -> None:
    _, create_mock = mocked_client
    create_mock.return_value = valid_response

    llm_provider: LLMProvider = provider

    result = llm_provider.generate(prompt)

    assert result.answer == DEFAULT_ANSWER
    assert result.status == "answered"


@pytest.mark.parametrize(
    "text",
    [
        DEFAULT_JSON,
        '{"answer": "Unfinished response',
        "",
    ],
)
def test_incomplete_response_rejected_before_parsing(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    text: str,
) -> None:
    _, create_mock = mocked_client

    create_mock.return_value = make_response(
        text=text,
        status="incomplete",
    )

    with pytest.raises(LLMIncompleteResponseError):
        provider.generate(prompt)

    create_mock.assert_called_once()


@pytest.mark.parametrize(
    "status",
    [
        "failed",
        "cancelled",
        "queued",
        "in_progress",
        None,
    ],
)
def test_non_completed_response_is_rejected(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    status: str | None,
) -> None:
    _, create_mock = mocked_client

    create_mock.return_value = make_response(
        status=status,
    )

    with pytest.raises(LLMResponseError) as exc_info:
        provider.generate(prompt)

    assert type(exc_info.value) is LLMResponseError


def test_completed_response_with_refusal(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
) -> None:
    _, create_mock = mocked_client

    refusal = ResponseOutputRefusal.model_construct(
        type="refusal",
        refusal="I cannot assist with that request.",
    )

    message = ResponseOutputMessage.model_construct(
        id="msg_refusal",
        type="message",
        role="assistant",
        status="completed",
        content=[refusal],
    )

    create_mock.return_value = make_response(
        output=[message],
    )

    with pytest.raises(LLMRefusalError):
        provider.generate(prompt)


def test_refusal_detected_even_with_text_content(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
) -> None:
    _, create_mock = mocked_client

    message = make_message(DEFAULT_JSON)

    message.content.append(
        ResponseOutputRefusal.model_construct(
            type="refusal",
            refusal="Refused.",
        )
    )

    create_mock.return_value = make_response(
        output=[message],
    )

    with pytest.raises(LLMRefusalError):
        provider.generate(prompt)


def test_unexpected_tool_call_is_rejected(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
) -> None:
    _, create_mock = mocked_client

    tool_call = ResponseFunctionToolCall.model_construct(
        id="fc_test",
        type="function_call",
        call_id="call_test",
        name="create_support_ticket",
        arguments="{}",
        status="completed",
    )

    create_mock.return_value = make_response(
        output=[
            tool_call,
            make_message(DEFAULT_JSON),
        ],
    )

    with pytest.raises(LLMResponseError):
        provider.generate(prompt)

    create_mock.assert_called_once()


def test_missing_assistant_message(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
) -> None:
    _, create_mock = mocked_client

    create_mock.return_value = make_response(
        output=[],
    )

    with pytest.raises(LLMResponseError):
        provider.generate(prompt)


def test_multiple_assistant_messages_rejected(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
) -> None:
    _, create_mock = mocked_client

    create_mock.return_value = make_response(
        output=[
            make_message(DEFAULT_JSON),
            make_message(DEFAULT_JSON),
        ],
    )

    with pytest.raises(LLMResponseError):
        provider.generate(prompt)


@pytest.mark.parametrize(
    ("status", "role"),
    [
        ("incomplete", "assistant"),
        ("in_progress", "assistant"),
        ("completed", "user"),
    ],
)
def test_invalid_assistant_message(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    status: str,
    role: str,
) -> None:
    _, create_mock = mocked_client

    message = make_message(
        DEFAULT_JSON,
        status=status,
        role=role,
    )

    create_mock.return_value = make_response(
        output=[message],
    )

    with pytest.raises(LLMResponseError):
        provider.generate(prompt)


@pytest.mark.parametrize("content_count", [0, 2])
def test_invalid_message_content_count(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    content_count: int,
) -> None:
    _, create_mock = mocked_client

    message = make_message(DEFAULT_JSON)

    message.content = [
        ResponseOutputText.model_construct(
            type="output_text",
            text=DEFAULT_JSON,
            annotations=[],
        )
        for _ in range(content_count)
    ]

    create_mock.return_value = make_response(
        output=[message],
    )

    with pytest.raises(LLMResponseError):
        provider.generate(prompt)


@pytest.mark.parametrize(
    "text",
    ["", "   ", "\n\t"],
)
def test_empty_output_text_rejected(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    text: str,
) -> None:
    _, create_mock = mocked_client

    create_mock.return_value = make_response(
        text=text,
    )

    with pytest.raises(LLMResponseError):
        provider.generate(prompt)


@pytest.mark.parametrize(
    "text",
    [
        "Plain text instead of JSON",
        '{"answer": "Unfinished',
        "{}",
        "[]",
        "null",
        '{"answer": 123, "status": "answered"}',
        '{"answer": true, "status": "answered"}',
        '{"answer": null, "status": "answered"}',
        '{"answer": "", "status": "answered"}',
        '{"answer": "   ", "status": "answered"}',
        '{"answer": "Valid", "status": "answered", "extra": true}',
    ],
)
def test_invalid_generated_answer_rejected(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    text: str,
) -> None:
    _, create_mock = mocked_client

    create_mock.return_value = make_response(
        text=text,
    )

    with pytest.raises(LLMResponseError) as exc_info:
        provider.generate(prompt)

    assert isinstance(
        exc_info.value.__cause__,
        ValidationError,
    )

    create_mock.assert_called_once()


def test_markdown_wrapped_json_is_rejected(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
) -> None:
    _, create_mock = mocked_client

    text = f"```json\n{DEFAULT_JSON}\n```"

    create_mock.return_value = make_response(
        text=text,
    )

    with pytest.raises(LLMResponseError):
        provider.generate(prompt)


@pytest.mark.parametrize(
    "field",
    ["id", "model"],
)
@pytest.mark.parametrize(
    "value",
    ["", "   ", None, 123],
)
def test_invalid_response_metadata(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    valid_response: Response,
    field: str,
    value: object,
) -> None:
    _, create_mock = mocked_client

    create_mock.return_value = valid_response.model_copy(
        update={field: value},
    )

    with pytest.raises(LLMResponseError) as exc_info:
        provider.generate(prompt)

    assert isinstance(
        exc_info.value.__cause__,
        ValidationError,
    )


@pytest.mark.parametrize(
    ("input_tokens", "output_tokens", "total_tokens"),
    [
        (-1, 20, 19),
        (100, -1, 99),
        (100, 20, 999),
        (True, 20, 21),
        (100, 1.5, 101.5),
        ("100", 20, 120),
    ],
)
def test_invalid_response_usage(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    input_tokens: object,
    output_tokens: object,
    total_tokens: object,
) -> None:
    _, create_mock = mocked_client

    usage = ResponseUsage.model_construct(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )

    create_mock.return_value = make_response(
        usage=usage,
    )

    with pytest.raises(LLMResponseError) as exc_info:
        provider.generate(prompt)

    assert isinstance(
        exc_info.value.__cause__,
        ValidationError,
    )


@pytest.mark.parametrize(
    "error_name",
    [
        "connection",
        "timeout",
        "rate_limit",
        "server_error",
        "api_error",
    ],
)
def test_api_error_is_wrapped(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    error_name: str,
) -> None:
    _, create_mock = mocked_client

    request = httpx2.Request(
        "POST",
        "https://api.openai.com/v1/responses",
    )

    original_error: APIError

    if error_name == "connection":
        original_error = APIConnectionError(
            request=request,
        )

    elif error_name == "timeout":
        original_error = APITimeoutError(
            request=request,
        )

    elif error_name == "rate_limit":
        original_error = RateLimitError(
            "Rate limit exceeded",
            response=httpx2.Response(
                429,
                request=request,
            ),
            body=None,
        )

    elif error_name == "server_error":
        original_error = InternalServerError(
            "Internal server error",
            response=httpx2.Response(
                500,
                request=request,
            ),
            body=None,
        )

    else:
        original_error = APIError(
            "Unexpected API error",
            request=request,
            body=None,
        )

    create_mock.side_effect = original_error

    with pytest.raises(LLMRequestError) as exc_info:
        provider.generate(prompt)

    assert exc_info.value.__cause__ is original_error

    create_mock.assert_called_once()


def test_unexpected_programming_error_is_not_wrapped(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
) -> None:
    _, create_mock = mocked_client

    original_error = RuntimeError("Unexpected programming error")
    create_mock.side_effect = original_error

    with pytest.raises(RuntimeError) as exc_info:
        provider.generate(prompt)

    assert exc_info.value is original_error

    create_mock.assert_called_once()


# Task 2.5 — Answer Status Contract


@pytest.mark.parametrize(
    "status",
    ["answered", "abstained"],
)
def test_provider_preserves_answer_status(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    status: str,
) -> None:
    _, create_mock = mocked_client

    answer = DEFAULT_ANSWER if status == "answered" else "Not enough information."

    create_mock.return_value = make_response(
        text=json.dumps(
            {
                "answer": answer,
                "status": status,
            }
        ),
    )

    result = provider.generate(prompt)

    assert result.answer == answer
    assert result.status == status

    create_mock.assert_called_once()


@pytest.mark.parametrize(
    "payload",
    [
        {"answer": "Answer"},
        {"answer": "Answer", "status": ""},
        {"answer": "Answer", "status": "unknown"},
        {"answer": "Answer", "status": "success"},
        {"answer": "Answer", "status": "ANSWERED"},
        {"answer": "Answer", "status": " answered "},
        {"answer": "Answer", "status": None},
        {"answer": "Answer", "status": True},
        {"answer": "Answer", "status": 1},
        {"status": "answered"},
    ],
)
def test_provider_rejects_invalid_status_contract(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    payload: dict[str, object],
) -> None:
    _, create_mock = mocked_client

    create_mock.return_value = make_response(
        text=json.dumps(payload),
    )

    with pytest.raises(LLMResponseError) as exc_info:
        provider.generate(prompt)

    assert isinstance(
        exc_info.value.__cause__,
        ValidationError,
    )

    create_mock.assert_called_once()


def test_provider_requests_status_in_schema(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    valid_response: Response,
) -> None:
    _, create_mock = mocked_client

    create_mock.return_value = valid_response

    provider.generate(prompt)

    request = create_mock.call_args.kwargs
    schema = request["text"]["format"]["schema"]

    assert set(schema["required"]) == {
        "answer",
        "status",
    }

    assert set(schema["properties"]) == {
        "answer",
        "status",
    }

    assert set(schema["properties"]["status"]["enum"]) == {
        "answered",
        "abstained",
    }

    assert schema["additionalProperties"] is False
    assert request["text"]["format"]["strict"] is True


def test_abstention_preserves_response_metadata(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
) -> None:
    _, create_mock = mocked_client

    create_mock.return_value = make_response(
        text=json.dumps(
            {
                "answer": "I do not have enough information.",
                "status": "abstained",
            }
        ),
        usage=make_usage(),
    )

    result = provider.generate(prompt)

    assert result.status == "abstained"
    assert result.answer == "I do not have enough information."
    assert result.model == "gpt-4o-mini-2024-07-18"
    assert result.response_id == "resp_test"

    assert result.usage == TokenUsage(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
    )


def test_abstention_is_not_sdk_refusal(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
) -> None:
    _, create_mock = mocked_client

    create_mock.return_value = make_response(
        text=json.dumps(
            {
                "answer": "Insufficient context.",
                "status": "abstained",
            }
        ),
        status="completed",
    )

    result = provider.generate(prompt)

    assert isinstance(result, LLMResult)
    assert result.status == "abstained"
    assert result.answer == "Insufficient context."

    create_mock.assert_called_once()


@pytest.mark.parametrize(
    "reasoning_effort",
    ["none", "low", "medium"],
)
def test_reasoning_effort_forwarded_to_sdk(
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    valid_response: Response,
    reasoning_effort: ReasoningEffort,
) -> None:
    client, create_mock = mocked_client
    create_mock.return_value = valid_response

    provider = OpenAILLMProvider(
        client=client,
        model=TEST_MODEL,
        reasoning_effort=reasoning_effort,
    )

    create_mock.assert_not_called()

    provider.generate(prompt)

    create_mock.assert_called_once()

    kwargs = create_mock.call_args.kwargs

    assert kwargs["model"] == TEST_MODEL
    assert kwargs["reasoning"] == {"effort": reasoning_effort}
    assert kwargs["max_output_tokens"] == 512
    assert "reasoning_effort" not in kwargs


@pytest.mark.parametrize(
    "reasoning_effort",
    [
        "high",
        "xhigh",
        "max",
        "invalid",
        "",
        "   ",
        "NONE",
        "LOW",
        " low ",
        "\nmedium\t",
    ],
)
def test_invalid_reasoning_effort_value(
    mocked_client: tuple[OpenAI, Mock],
    reasoning_effort: str,
) -> None:
    client, create_mock = mocked_client

    with pytest.raises(ValueError, match="reasoning_effort"):
        OpenAILLMProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort=cast(ReasoningEffort, reasoning_effort),
        )

    create_mock.assert_not_called()


@pytest.mark.parametrize(
    "reasoning_effort",
    [
        None,
        123,
        True,
        False,
        1.5,
        [],
        {},
        b"low",
    ],
)
def test_invalid_reasoning_effort_type(
    mocked_client: tuple[OpenAI, Mock],
    reasoning_effort: object,
) -> None:
    client, create_mock = mocked_client

    with pytest.raises(TypeError, match="reasoning_effort"):
        OpenAILLMProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort=cast(ReasoningEffort, reasoning_effort),
        )

    create_mock.assert_not_called()
