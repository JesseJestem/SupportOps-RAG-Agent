from typing import get_args

from openai import APIError, OpenAI
from openai.types.responses import ResponseInputParam

from supportops.llm.exceptions import LLMRequestError
from supportops.llm.models import GeneratedAnswer, LLMResult, ReasoningEffort
from supportops.llm.response_parser import parse_llm_response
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

        return parse_llm_response(response)
