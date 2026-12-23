from copy import deepcopy
from typing import get_args

from openai import OpenAI

from supportops.llm.models import ReasoningEffort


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
        if tool_definition.get("type") != "function":
            raise ValueError("tool_definition.type must be 'function'")
        name = tool_definition.get("name")
        if not isinstance(name, str) or not name or name != name.strip():
            raise ValueError("Invalid tool_definition.name")
        if not isinstance(tool_definition.get("parameters"), dict):
            raise TypeError("tool_definition.parameters must be a dictionary")
        if tool_definition.get("strict") is not True:
            raise ValueError("tool_definition.strict must be True")

        self._client = client
        self._model = normalized_model
        self._reasoning_effort = reasoning_effort
        self._tool_definition = deepcopy(tool_definition)
        self._max_output_tokens = max_output_tokens
