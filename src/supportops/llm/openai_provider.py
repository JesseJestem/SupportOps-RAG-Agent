from typing import get_args

from openai import APIError, OpenAI
from openai.types.responses import Response, ResponseInputParam, ResponseOutputMessage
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
from supportops.prompts.models import PromptResult


class OpenAILLMProvider:
    def __init__(
        self,
        client: OpenAI,
        model: str,
        reasoning_effort: ReasoningEffort,
        max_output_tokens: int = 512,
    ) -> None:
        if not isinstance(model, str):
            raise TypeError("model must be a string")

        normalized_model = model.strip()
        if not normalized_model:
            raise ValueError("model is empty")

        if not isinstance(reasoning_effort, str):
            raise TypeError("reasoning_effort must be a string")

        if reasoning_effort not in get_args(ReasoningEffort):
            raise ValueError("Unsupported reasoning_effort")

        if not isinstance(max_output_tokens, int) or isinstance(max_output_tokens, bool):
            raise TypeError("max_output_tokens must be a positive integer")
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")

        self._client = client
        self._model = normalized_model
        self._reasoning_effort = reasoning_effort
        self._max_output_tokens = max_output_tokens

    @property
    def model(self) -> str:
        return self._model

    def generate(
        self,
        prompt: PromptResult,
    ) -> LLMResult:
        if not isinstance(prompt, PromptResult):
            raise TypeError("Prompt must be a PromptResult")

        messages: ResponseInputParam = [
            {
                "role": "developer",
                "content": prompt.developer_message,
            },
            {
                "role": "user",
                "content": prompt.user_message,
            },
        ]

        schema = GeneratedAnswer.model_json_schema()

        try:
            response = self._client.responses.create(
                model=self._model,
                input=messages,
                max_output_tokens=self._max_output_tokens,
                reasoning={"effort": self._reasoning_effort},
                store=False,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "support_answer",
                        "strict": True,
                        "schema": schema,
                    },
                },
            )
        except APIError as exc:
            raise LLMRequestError("LLM request failed") from exc

        return self._parse_response(response)

    def _extract_output_text(
        self,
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

        if not len(messages) == 1:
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

    def _parse_response(
        self,
        response: Response,
    ) -> LLMResult:
        output_text = self._extract_output_text(response)

        try:
            generated_answer = GeneratedAnswer.model_validate_json(output_text)
        except ValidationError as exc:
            raise LLMResponseError("Invalid generated answer") from exc

        try:
            usage: TokenUsage | None = None
            if response.usage is not None:
                usage = TokenUsage(
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                    total_tokens=response.usage.total_tokens,
                )
        except ValidationError as exc:
            raise LLMResponseError("Invalid response metadata") from exc

        try:
            result = LLMResult(
                answer=generated_answer.answer,
                status=generated_answer.status,
                model=response.model,
                response_id=response.id,
                usage=usage,
            )
        except ValidationError as exc:
            raise LLMResponseError("Invalid response metadata") from exc

        return result
