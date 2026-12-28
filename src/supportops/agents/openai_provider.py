import json
from copy import deepcopy
from typing import cast, get_args

from openai import APIError, OpenAI
from openai.types.responses import (
    FunctionToolParam,
    Response,
    ResponseFunctionToolCall,
    ResponseInputParam,
    ResponseOutputMessage,
    ResponseReasoningItem,
)
from pydantic import BaseModel, ValidationError

from supportops.agents.models import (
    AgentFinalAnswer,
    AgentStep,
    AgentToolOutput,
    AgentToolRequest,
)
from supportops.llm.exceptions import (
    LLMIncompleteResponseError,
    LLMRequestError,
    LLMResponseError,
)
from supportops.llm.models import GeneratedAnswer, ReasoningEffort
from supportops.llm.response_parser import parse_llm_response, parse_token_usage
from supportops.prompts.models import PromptResult
from supportops.tools.models import ToolCall


class OpenAIAgentProvider:
    def __init__(
        self,
        client: OpenAI,
        model: str,
        reasoning_effort: ReasoningEffort,
        tool_definitions: list[dict[str, object]],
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

        if not isinstance(tool_definitions, list):
            raise TypeError("tool_definitions must be a list")

        if not tool_definitions:
            raise ValueError("At least one tool definition is required")

        validated_tools: dict[str, FunctionToolParam] = {}

        for definition in tool_definitions:
            tool = self._build_tool_definition(definition)

            name = tool["name"]

            if name in validated_tools:
                raise ValueError(f"Duplicate tool name: {name}")

            validated_tools[name] = tool

        self._client = client
        self._model = normalized_model
        self._reasoning_effort = reasoning_effort
        self._tool_definitions = validated_tools
        self._max_output_tokens = max_output_tokens

    @staticmethod
    def _build_tool_definition(
        definition: dict[str, object],
    ) -> FunctionToolParam:
        if not isinstance(definition, dict):
            raise TypeError("tool_definition must be a dictionary")

        for field in ("type", "name", "parameters", "strict"):
            if field not in definition:
                raise ValueError(f"Missing tool_definition.{field}")

        tool_type = definition["type"]
        name = definition["name"]
        parameters = definition["parameters"]
        strict = definition["strict"]
        description = definition.get("description")

        if not isinstance(tool_type, str):
            raise TypeError("tool_definition.type must be a string")

        if tool_type != "function":
            raise ValueError("tool_definition.type must be 'function'")

        if not isinstance(name, str):
            raise TypeError("tool_definition.name must be a string")

        if not name or name != name.strip():
            raise ValueError("Invalid tool_definition.name")

        if not isinstance(parameters, dict):
            raise TypeError("tool_definition.parameters must be a dictionary")

        if not isinstance(strict, bool):
            raise TypeError("tool_definition.strict must be a boolean")

        if not strict:
            raise ValueError("tool_definition.strict must be True")

        if "description" in definition and not isinstance(description, str):
            raise TypeError("tool_definition.description must be a string")

        result: FunctionToolParam = {
            "type": "function",
            "name": name,
            "parameters": deepcopy(parameters),
            "strict": True,
        }

        if isinstance(description, str):
            result["description"] = description

        return result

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
        tools = deepcopy(list(self._tool_definitions.values()))

        try:
            return self._client.responses.create(
                model=self._model,
                input=input_items,
                tools=tools,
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

    @staticmethod
    def _serialize_continuation(
        input_items: ResponseInputParam,
        response: Response,
    ) -> str:
        def dump_item(item: object) -> object:
            if isinstance(item, BaseModel):
                return item.model_dump(mode="json", exclude_none=True)

            raise TypeError("Unsupported item type")

        try:
            return json.dumps(
                [*input_items, *response.output],
                default=dump_item,
                ensure_ascii=False,
                allow_nan=False,
            )
        except (TypeError, ValueError, RecursionError) as exc:
            raise LLMResponseError("Invalid continuation state") from exc

    def _parse_tool_request(
        self,
        response: Response,
        input_items: ResponseInputParam,
        item: ResponseFunctionToolCall,
    ) -> AgentToolRequest:
        if item.name not in self._tool_definitions:
            raise LLMResponseError("Unexpected tool name")

        if item.status not in (None, "completed"):
            raise LLMResponseError("Function call is not completed")

        try:
            call = ToolCall(
                call_id=item.call_id,
                name=item.name,
                arguments=item.arguments,
            )

            return AgentToolRequest(
                call=call,
                continuation=self._serialize_continuation(input_items, response),
                model=response.model,
                response_id=response.id,
                usage=parse_token_usage(response),
            )
        except ValidationError as exc:
            raise LLMResponseError("Invalid tool request") from exc

    def _parse_step(
        self,
        response: Response,
        input_items: ResponseInputParam,
    ) -> AgentStep:
        if response.status == "incomplete":
            raise LLMIncompleteResponseError("LLM response is incomplete")

        if response.status != "completed":
            raise LLMResponseError("LLM response is not completed")

        decision: ResponseOutputMessage | ResponseFunctionToolCall | None = None

        for item in response.output:
            if isinstance(item, ResponseReasoningItem) and item.type == "reasoning":
                continue

            if not isinstance(item, (ResponseOutputMessage, ResponseFunctionToolCall)):
                raise LLMResponseError("Unsupported agent output")

            if decision is not None:
                raise LLMResponseError("Expected exactly one message or function call")

            decision = item

        if isinstance(decision, ResponseOutputMessage) and decision.type == "message":
            return AgentFinalAnswer(
                result=parse_llm_response(response),
            )

        if isinstance(decision, ResponseFunctionToolCall) and decision.type == "function_call":
            return self._parse_tool_request(
                response=response,
                input_items=input_items,
                item=decision,
            )

        raise LLMResponseError("Expected one message or function call")

    def start(self, prompt: PromptResult) -> AgentStep:
        input_items = self._build_initial_input(prompt)

        response = self._create_response(input_items)

        return self._parse_step(response, input_items)

    @staticmethod
    def _deserialize_continuation(
        continuation: str,
    ) -> ResponseInputParam:
        def is_valid_item(item: dict[str, object]) -> bool:
            item_type = item.get("type")

            if item_type == "reasoning":
                ResponseReasoningItem.model_validate(item, strict=True)
                return True

            if item_type == "function_call":
                call = ResponseFunctionToolCall.model_validate(item, strict=True)
                return (
                    call.status in (None, "completed")
                    and bool(call.call_id.strip())
                    and call.call_id == call.call_id.strip()
                    and bool(call.name.strip())
                    and call.name == call.name.strip()
                    and bool(call.arguments.strip())
                )

            if item_type == "function_call_output":
                call_id = item.get("call_id")
                output = item.get("output")

                return (
                    isinstance(call_id, str)
                    and bool(call_id.strip())
                    and call_id == call_id.strip()
                    and isinstance(output, str)
                    and bool(output.strip())
                )

            return False

        try:
            data = json.loads(continuation)

            if (
                not isinstance(data, list)
                or len(data) < 3
                or not all(isinstance(item, dict) for item in data)
            ):
                raise ValueError("Invalid continuation structure")

            if not all(
                item.get("role") == role
                and set(item) == {"role", "content"}
                and isinstance(item.get("content"), str)
                and bool(item["content"].strip())
                for item, role in zip(
                    data[:2],
                    ("developer", "user"),
                    strict=True,
                )
            ):
                raise ValueError("Invalid continuation messages")

            if not all(is_valid_item(item) for item in data[2:]):
                raise ValueError("Invalid continuation item")

            actions = [item for item in data[2:] if item.get("type") != "reasoning"]

            calls = actions[::2]
            outputs = actions[1::2]

            if (
                len(calls) != len(outputs) + 1
                or not all(item["type"] == "function_call" for item in calls)
                or not all(
                    output["type"] == "function_call_output"
                    and output["call_id"] == call["call_id"]
                    for call, output in zip(calls[:-1], outputs, strict=True)
                )
            ):
                raise ValueError("Invalid continuation sequence")

            return cast(ResponseInputParam, data)

        except (ValueError, TypeError, RecursionError) as exc:
            raise LLMResponseError("Invalid continuation") from exc

    def continue_with_tool_output(
        self,
        request: AgentToolRequest,
        output: AgentToolOutput,
    ) -> AgentStep:
        if not isinstance(request, AgentToolRequest):
            raise TypeError("request must be an AgentToolRequest")

        if not isinstance(output, AgentToolOutput):
            raise TypeError("output must be an AgentToolOutput")

        if request.call.call_id != output.call_id:
            raise ValueError("Tool call ID mismatch")

        input_items = self._deserialize_continuation(request.continuation)

        saved_call = next(
            (
                item
                for item in reversed(input_items)
                if isinstance(item, dict) and item.get("type") == "function_call"
            ),
            None,
        )

        if (
            saved_call is None
            or saved_call.get("call_id") != request.call.call_id
            or saved_call.get("name") != request.call.name
            or saved_call.get("arguments") != request.call.arguments
            or request.call.name not in self._tool_definitions
        ):
            raise LLMResponseError("Continuation does not match tool request")

        input_items.append(
            {
                "type": "function_call_output",
                "call_id": output.call_id,
                "output": output.output,
            }
        )

        response = self._create_response(input_items)

        return self._parse_step(response, input_items)
