from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from supportops.llm.models import LLMResult, TokenUsage
from supportops.tools.models import ToolCall


def _identifier(value: str) -> str:
    if not value or value != value.strip():
        raise ValueError("Expected a nonempty identifier without surrounding whitespace")
    return value


def _non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("Expected non-blank text")
    return value


Identifier = Annotated[str, AfterValidator(_identifier)]
NonBlankText = Annotated[str, AfterValidator(_non_blank)]


class AgentFinalAnswer(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )
    kind: Literal["final_answer"] = "final_answer"
    result: LLMResult


class AgentToolRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )
    kind: Literal["tool_call"] = "tool_call"
    call: ToolCall
    continuation: NonBlankText = Field(repr=False)
    model: Identifier
    response_id: Identifier
    usage: TokenUsage | None = None


class AgentToolOutput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )
    call_id: Identifier
    output: NonBlankText


AgentStep = Annotated[
    AgentFinalAnswer | AgentToolRequest,
    Field(discriminator="kind"),
]
