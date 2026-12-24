from typing import Literal, Self

from pydantic import BaseModel, model_validator

AbstentionReason = Literal[
    "no_context",
    "model_abstained",
    "missing_citations",
    "invalid_citations",
    "step_limit_reached",
    "tool_call_limit_reached",
    "repeated_tool_call",
]


class AnswerDecision(BaseModel):
    answer: str
    sources: list[str]
    abstention_reason: AbstentionReason | None = None

    @model_validator(mode="after")
    def validate_consistency(self) -> Self:
        if not self.answer.strip():
            raise ValueError("Answer cannot be empty")

        if self.abstention_reason is None:
            if not self.sources:
                raise ValueError("Accepted answer must contain sources")

        elif self.sources:
            raise ValueError("Abstained answer cannot contain sources")

        return self
