import json
from collections.abc import Iterator
from typing import cast
from unittest.mock import Mock, patch

import httpx2
import pytest
from openai import APIConnectionError, OpenAI, RateLimitError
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
    LLMStatus,
    ReasoningEffort,
    TokenUsage,
)
from supportops.llm.openai_provider import OpenAILLMProvider
from supportops.llm.response_parser import parse_llm_response
from supportops.prompts.models import PromptResult

TEST_MODEL = "test-model"
ANSWER = "Reset your password. [Source 1]"
VALID_JSON = json.dumps({"answer": ANSWER, "status": "answered"})


# Fixtures and response factories


@pytest.fixture
def mocked_client() -> Iterator[tuple[OpenAI, Mock]]:
    with (
        OpenAI(api_key="test-api-key", max_retries=0) as client,
        patch.object(client.responses, "create", autospec=True) as create,
    ):
        yield client, create


@pytest.fixture
def provider(mocked_client: tuple[OpenAI, Mock]) -> OpenAILLMProvider:
    client, _ = mocked_client

    return OpenAILLMProvider(
        client=client,
        model=TEST_MODEL,
        reasoning_effort="none",
    )


@pytest.fixture
def prompt() -> PromptResult:
    return PromptResult(
        developer_message="Answer using the provided context.",
        user_message='{"question":"How can I reset my password?"}',
    )


def make_message(
    text: str = VALID_JSON,
    *,
    role: str = "assistant",
    status: str = "completed",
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


def make_response(
    text: str = VALID_JSON,
    *,
    status: str | None = "completed",
    output: list[ResponseOutputItem] | None = None,
    usage: ResponseUsage | None = None,
) -> Response:
    return Response.model_construct(
        id="resp_test",
        model="resolved-test-model",
        status=status,
        output=[make_message(text)] if output is None else output,
        usage=usage,
        incomplete_details=None,
    )


# Provider configuration


@pytest.mark.parametrize(
    "model,effort,budget,error",
    [
        ("   ", "none", 512, ValueError),
        (None, "none", 512, TypeError),
        (TEST_MODEL, "none", 0, ValueError),
        (TEST_MODEL, "none", True, TypeError),
        (TEST_MODEL, "high", 512, ValueError),
        (TEST_MODEL, None, 512, TypeError),
    ],
    ids=[
        "blank-model",
        "invalid-model-type",
        "zero-budget",
        "boolean-budget",
        "unsupported-effort",
        "invalid-effort-type",
    ],
)
def test_invalid_provider_configuration(
    model: object,
    effort: object,
    budget: object,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        OpenAILLMProvider(
            client=cast(OpenAI, Mock()),
            model=cast(str, model),
            reasoning_effort=cast(ReasoningEffort, effort),
            max_output_tokens=cast(int, budget),
        )


def test_invalid_prompt_stops_sdk_call(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
) -> None:
    _, create = mocked_client

    with pytest.raises(TypeError):
        provider.generate(cast(PromptResult, None))

    create.assert_not_called()


# Responses API contract


def test_responses_api_request_contract(
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
) -> None:
    client, create = mocked_client
    create.return_value = make_response()

    provider = OpenAILLMProvider(
        client=client,
        model=f"  {TEST_MODEL}  ",
        reasoning_effort="low",
        max_output_tokens=350,
    )

    result = provider.generate(prompt)

    assert provider.model == TEST_MODEL
    assert result.answer == ANSWER
    assert result.usage is None

    create.assert_called_once()
    request = create.call_args.kwargs

    assert request["model"] == TEST_MODEL
    assert request["max_output_tokens"] == 350
    assert request["reasoning"] == {"effort": "low"}
    assert request["store"] is False

    assert request["input"] == [
        {"role": "developer", "content": prompt.developer_message},
        {"role": "user", "content": prompt.user_message},
    ]

    output_format = request["text"]["format"]

    assert output_format["type"] == "json_schema"
    assert output_format["name"] == "support_answer"
    assert output_format["strict"] is True

    schema = output_format["schema"]

    assert schema == GeneratedAnswer.model_json_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"answer", "status"}
    assert set(schema["properties"]) == {"answer", "status"}
    assert set(schema["properties"]["status"]["enum"]) == {
        "answered",
        "abstained",
    }


@pytest.mark.parametrize("status", ["answered", "abstained"])
def test_generation_preserves_answer_and_metadata(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    status: LLMStatus,
) -> None:
    _, create = mocked_client

    answer = "  パスワードを再設定してください。🔐\n"

    reasoning = ResponseReasoningItem.model_construct(
        id="rs_test",
        type="reasoning",
        summary=[],
    )

    usage = ResponseUsage.model_construct(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
    )

    message = make_message(
        json.dumps({"answer": answer, "status": status}, ensure_ascii=False)
    )

    create.return_value = make_response(
        output=[reasoning, message],
        usage=usage,
    )

    result = provider.generate(prompt)

    assert result == LLMResult(
        answer=answer,
        status=status,
        model="resolved-test-model",
        response_id="resp_test",
        usage=TokenUsage(
            input_tokens=100,
            output_tokens=20,
            total_tokens=120,
        ),
    )


# SDK error handling


@pytest.mark.parametrize("rate_limited", [False, True], ids=["connection", "rate-limit"])
def test_sdk_error_is_wrapped(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    rate_limited: bool,
) -> None:
    _, create = mocked_client

    request = httpx2.Request("POST", "https://api.openai.com/v1/responses")

    error = (
        RateLimitError(
            "Rate limit exceeded",
            response=httpx2.Response(429, request=request),
            body=None,
        )
        if rate_limited
        else APIConnectionError(request=request)
    )

    create.side_effect = error

    with pytest.raises(LLMRequestError) as exc_info:
        provider.generate(prompt)

    assert exc_info.value.__cause__ is error


def test_programming_error_is_not_wrapped(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
) -> None:
    _, create = mocked_client
    error = RuntimeError("Programming error")
    create.side_effect = error

    with pytest.raises(RuntimeError) as exc_info:
        provider.generate(prompt)

    assert exc_info.value is error


# Response status and refusals


@pytest.mark.parametrize(
    "status,error",
    [
        ("incomplete", LLMIncompleteResponseError),
        ("failed", LLMResponseError),
        ("in_progress", LLMResponseError),
        (None, LLMResponseError),
    ],
)
def test_non_completed_response(
    status: str | None,
    error: type[LLMResponseError],
) -> None:
    response = make_response(status=status)

    with pytest.raises(error) as exc_info:
        parse_llm_response(response)

    assert type(exc_info.value) is error


@pytest.mark.parametrize("include_text", [False, True])
def test_refusal_takes_priority_over_output_text(
    provider: OpenAILLMProvider,
    mocked_client: tuple[OpenAI, Mock],
    prompt: PromptResult,
    include_text: bool,
) -> None:
    _, create = mocked_client
    message = make_message()

    refusal = ResponseOutputRefusal.model_construct(
        type="refusal",
        refusal="Request refused",
    )

    if include_text:
        message.content.append(refusal)
    else:
        message.content = [refusal]

    create.return_value = make_response(output=[message])

    with pytest.raises(LLMRefusalError):
        provider.generate(prompt)


# Response structure


@pytest.mark.parametrize(
    "output",
    [
        [],
        [make_message(), make_message()],
        [make_message(role="user")],
        [make_message(status="incomplete")],
        [make_message().model_copy(update={"content": []})],
        [
            make_message().model_copy(
                update={"content": make_message().content * 2}
            )
        ],
        [make_message("   ")],
        [
            ResponseFunctionToolCall.model_construct(
                type="function_call",
                id="fc_test",
                call_id="call_test",
                name="create_support_ticket",
                arguments="{}",
                status="completed",
            ),
            make_message(),
        ],
    ],
    ids=[
        "missing-message",
        "multiple-messages",
        "invalid-role",
        "incomplete-message",
        "missing-content",
        "multiple-content-items",
        "blank-output",
        "unexpected-tool-call",
    ],
)
def test_invalid_response_structure(
    output: list[ResponseOutputItem],
) -> None:
    response = make_response(output=output)

    with pytest.raises(LLMResponseError):
        parse_llm_response(response)


@pytest.mark.parametrize(
    "text",
    [
        '{"answer":"unfinished',
        '{"status":"answered"}',
        '{"answer":"Example"}',
        '{"answer":"Example","status":"unknown"}',
        '{"answer":"Example","status":"answered","extra":true}',
        f"```json\n{VALID_JSON}\n```",
    ],
    ids=[
        "malformed-json",
        "missing-answer",
        "missing-status",
        "unknown-status",
        "extra-field",
        "markdown-wrapped-json",
    ],
)
def test_invalid_structured_output(text: str) -> None:
    with pytest.raises(LLMResponseError) as exc_info:
        parse_llm_response(make_response(text))

    assert isinstance(exc_info.value.__cause__, ValidationError)


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "   "),
        ("model", "   "),
        (
            "usage",
            ResponseUsage.model_construct(
                input_tokens=100,
                output_tokens=20,
                total_tokens=999,
            ),
        ),
    ],
    ids=["invalid-response-id", "invalid-model", "inconsistent-usage"],
)
def test_invalid_response_metadata(
    field: str,
    value: object,
) -> None:
    response = make_response().model_copy(update={field: value})

    with pytest.raises(LLMResponseError) as exc_info:
        parse_llm_response(response)

    assert isinstance(exc_info.value.__cause__, ValidationError)