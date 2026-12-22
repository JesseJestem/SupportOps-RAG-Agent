from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

LLMStatus = Literal["answered", "abstained"]
ReasoningEffort = Literal["none", "low", "medium"]


class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(strict=True)
    status: LLMStatus

    @field_validator("answer")
    @classmethod
    def validate_answer(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Empty answer")
        return value


class TokenUsage(BaseModel):
    input_tokens: int = Field(strict=True, ge=0)
    output_tokens: int = Field(strict=True, ge=0)
    total_tokens: int = Field(strict=True, ge=0)

    @model_validator(mode="after")
    def validate_total_tokens(self) -> Self:
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError("Total tokens incorrect")
        return self


class LLMResult(BaseModel):
    answer: str = Field(strict=True)
    status: LLMStatus
    model: str = Field(strict=True)
    response_id: str = Field(strict=True)
    usage: TokenUsage | None = None

    @field_validator("answer", "model", "response_id")
    @classmethod
    def validate_non_empty(
        cls,
        value: str,
        info: ValidationInfo,
    ) -> str:
        if not value.strip():
            raise ValueError(f"{info.field_name} must not be empty")

        return value
