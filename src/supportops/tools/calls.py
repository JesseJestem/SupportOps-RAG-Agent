import json
from dataclasses import dataclass

from supportops.tools.exceptions import ToolValidationError, UnknownToolError
from supportops.tools.knowledge_search import KnowledgeSearchTool
from supportops.tools.models import (
    KnowledgeSearchArgs,
    KnowledgeSearchResult,
    ToolCall,
)

MAX_TOOL_ARGUMENT_BYTES = 32 * 1024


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


def _unique_fields(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    fields: dict[str, object] = {}

    for key, value in pairs:
        if key in fields:
            raise ValueError("Duplicate JSON key")

        fields[key] = value

    return fields


def parse_search_args(
    arguments: str,
) -> KnowledgeSearchArgs:
    try:
        if (
            len(arguments) > MAX_TOOL_ARGUMENT_BYTES
            or len(arguments.encode("utf-8")) > MAX_TOOL_ARGUMENT_BYTES
        ):
            raise ToolValidationError("Tool arguments exceed the maximum allowed size")

        data = json.loads(
            arguments,
            object_pairs_hook=_unique_fields,
        )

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
