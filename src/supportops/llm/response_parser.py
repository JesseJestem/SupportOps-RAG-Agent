from openai.types.responses import Response, ResponseOutputMessage
from pydantic import ValidationError

from supportops.llm.exceptions import (
    LLMIncompleteResponseError,
    LLMRefusalError,
    LLMResponseError,
)
from supportops.llm.models import GeneratedAnswer, LLMResult, TokenUsage


def _extract_output_text(
    response: Response,
) -> str:
    if response.status == "incomplete":
        raise LLMIncompleteResponseError("LLM response is incomplete")

    if response.status != "completed":
        raise LLMResponseError("LLM response is not completed")

    messages: list[ResponseOutputMessage] = []
    for item in response.output:
        if isinstance(item, ResponseOutputMessage):
            messages.append(item)

    for message in messages:
        for content in message.content:
            if content.type == "refusal":
                raise LLMRefusalError("LLM refused to generate an answer")

    for item in response.output:
        if item.type not in ("message", "reasoning"):
            raise LLMResponseError("Unallowed response field")

    if len(messages) != 1:
        raise LLMResponseError("Unallowed message count")

    message = messages[0]

    if message.role != "assistant":
        raise LLMResponseError("Invalid message role")
    if message.status != "completed":
        raise LLMResponseError("Assistant message is not completed")
    if len(message.content) != 1:
        raise LLMResponseError("Expected exactly one content item")

    content = message.content[0]

    if content.type != "output_text":
        raise LLMResponseError("Unsupported message content type")

    output_text = content.text

    if not output_text.strip():
        raise LLMResponseError("Output is empty")

    return output_text


def parse_token_usage(
    response: Response,
) -> TokenUsage | None:
    usage = response.usage

    if usage is None:
        return None

    try:
        return TokenUsage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens,
        )
    except ValidationError as exc:
        raise LLMResponseError("Invalid response metadata") from exc


def parse_llm_response(
    response: Response,
) -> LLMResult:
    output_text = _extract_output_text(response)
    try:
        generated_answer = GeneratedAnswer.model_validate_json(output_text)
    except ValidationError as exc:
        raise LLMResponseError("Invalid generated answer") from exc

    usage = parse_token_usage(response)

    try:
        return LLMResult(
            answer=generated_answer.answer,
            status=generated_answer.status,
            model=response.model,
            response_id=response.id,
            usage=usage,
        )
    except ValidationError as exc:
        raise LLMResponseError("Invalid response metadata") from exc
