import json
from dataclasses import dataclass

from supportops.tools.exceptions import ToolValidationError, UnknownToolError
from supportops.tools.knowledge_search import KnowledgeSearchTool
from supportops.tools.models import (
    CreateSupportTicketArgs,
    KnowledgeSearchArgs,
    KnowledgeSearchResult,
    ToolCall,
)

MAX_TOOL_ARGUMENT_BYTES = 32 * 1024
CREATE_SUPPORT_TICKET_NAME = "create_support_ticket"


@dataclass
class SearchCallResult:
    call_id: str
    result: KnowledgeSearchResult


def search_definition(
    tool: KnowledgeSearchTool,
) -> dict[str, object]:
    return {
        "type": "function",
        "name": tool.name,
        "description": (
            "Search the SupportOps knowledge base for product and support information."
        ),
        "parameters": KnowledgeSearchArgs.model_json_schema(),
        "strict": True,
    }


def ticket_definition() -> dict[str, object]:
    return {
        "type": "function",
        "name": CREATE_SUPPORT_TICKET_NAME,
        "description": (
            "Prepare a support ticket for user confirmation when the user "
            "explicitly requests ticket creation. "
            "The ticket is not submitted until the user confirms it."
        ),
        "parameters": CreateSupportTicketArgs.model_json_schema(),
        "strict": True,
    }


def _unique_fields(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    fields: dict[str, object] = {}

    for key, value in pairs:
        if key in fields:
            raise ValueError("Duplicate JSON key")

        fields[key] = value

    return fields


def _decode_tool_arguments(arguments: str) -> object:
    if (
        len(arguments) > MAX_TOOL_ARGUMENT_BYTES
        or len(arguments.encode("utf-8")) > MAX_TOOL_ARGUMENT_BYTES
    ):
        raise ToolValidationError("Tool arguments exceed the maximum allowed size")

    return json.loads(arguments, object_pairs_hook=_unique_fields)


def parse_search_args(
    arguments: str,
) -> KnowledgeSearchArgs:
    try:
        data = _decode_tool_arguments(arguments)

        return KnowledgeSearchArgs.model_validate(data)

    except (ValueError, RecursionError) as exc:
        raise ToolValidationError("Invalid knowledge search arguments") from exc


def validate_search_call(
    call: ToolCall,
    tool: KnowledgeSearchTool,
) -> KnowledgeSearchArgs:
    if not isinstance(call, ToolCall):
        raise TypeError("call must be a ToolCall")
    if call.name != tool.name:
        raise UnknownToolError("call name and tool name are different")

    return parse_search_args(call.arguments)


def execute_search_call(
    call: ToolCall,
    tool: KnowledgeSearchTool,
) -> SearchCallResult:
    args = validate_search_call(call, tool)

    result = tool.execute(args)

    return SearchCallResult(
        call_id=call.call_id,
        result=result,
    )


def parse_ticket_args(
    arguments: str,
) -> CreateSupportTicketArgs:
    try:
        data = _decode_tool_arguments(arguments)

        return CreateSupportTicketArgs.model_validate(data)

    except (ValueError, RecursionError) as exc:
        raise ToolValidationError("Invalid support ticket arguments") from exc


def validate_ticket_call(
    call: ToolCall,
) -> CreateSupportTicketArgs:
    if not isinstance(call, ToolCall):
        raise TypeError("call must be a ToolCall")
    if call.name != CREATE_SUPPORT_TICKET_NAME:
        raise UnknownToolError("Unexpected support ticket tool name")

    return parse_ticket_args(call.arguments)
