from copy import deepcopy
from typing import get_args

from openai import APIError, OpenAI
from openai.types.responses import (
    FunctionToolParam,
    Response,
    ResponseInputParam,
)

from supportops.llm.exceptions import LLMRequestError
from supportops.llm.models import GeneratedAnswer, ReasoningEffort
from supportops.prompts.models import PromptResult


class OpenAIAgentProvider:
    def __init__(
        self,
        client: OpenAI,
        model: str,
        reasoning_effort: ReasoningEffort,
        tool_definition: dict[str, object],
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

        if not isinstance(tool_definition, dict):
            raise TypeError("tool_definition must be a dictionary")
        for field in ("type", "name", "parameters", "strict"):
            if field not in tool_definition:
                raise ValueError(f"Missing tool_definition.{field}")
        if not isinstance(tool_definition["type"], str):
            raise TypeError("tool_definition.type must be a string")
        if tool_definition["type"] != "function":
            raise ValueError("tool_definition.type must be 'function'")
        name = tool_definition["name"]
        if not isinstance(name, str):
            raise TypeError("tool_definition.name must be a string")
        if not name or name != name.strip():
            raise ValueError("Invalid tool_definition.name")
        if "description" in tool_definition and not isinstance(tool_definition["description"], str):
            raise TypeError("tool_definition.description must be a string")
        if not isinstance(tool_definition["parameters"], dict):
            raise TypeError("tool_definition.parameters must be a dictionary")
        if not isinstance(tool_definition["strict"], bool):
            raise TypeError("tool_definition.strict must be a boolean")
        if tool_definition["strict"] is not True:
            raise ValueError("tool_definition.strict must be True")

        self._client = client
        self._model = normalized_model
        self._reasoning_effort = reasoning_effort
        self._tool_definition = deepcopy(tool_definition)
        self._max_output_tokens = max_output_tokens

    def _build_tool_definition(self) -> FunctionToolParam:
        name = self._tool_definition["name"]
        parameters = self._tool_definition["parameters"]
        description = self._tool_definition.get("description")

        if not isinstance(name, str):
            raise TypeError("Invalid tool_definition.name")
        if not isinstance(parameters, dict):
            raise TypeError("Invalid tool_definition.parameters")

        definition: FunctionToolParam = {
            "type": "function",
            "name": name,
            "parameters": deepcopy(parameters),
            "strict": True,
        }

        if isinstance(description, str):
            definition["description"] = description

        return definition

    @staticmethod
    def _build_initial_input(prompt: PromptResult) -> ResponseInputParam:
        if not isinstance(prompt, PromptResult):
            raise TypeError("Prompt must be a PromptResult")

        return [
            {
                "role": "developer",
                "content": prompt.developer_message,
            },
            {
                "role": "user",
                "content": prompt.user_message,
            },
        ]

    def _create_response(
        self,
        input_items: ResponseInputParam,
    ) -> Response:
        schema = GeneratedAnswer.model_json_schema()
        tool_definition = self._build_tool_definition()

        try:
            return self._client.responses.create(
                model=self._model,
                input=input_items,
                tools=[tool_definition],
                tool_choice="auto",
                parallel_tool_calls=False,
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
