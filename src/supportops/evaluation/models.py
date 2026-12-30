from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

NonEmptyStr = Annotated[
    str,
    StringConstraints(min_length=1),
]


class EvaluationCase(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    id: NonEmptyStr
    split: Literal["dev", "test"]
    question: Annotated[str, StringConstraints(min_length=1, max_length=2000)]
    expected_behavior: Literal["answer", "abstention", "pending_action"]
    expected_sources: list[NonEmptyStr] = Field(default_factory=list)
    required_facts: list[NonEmptyStr] = Field(default_factory=list)
    expected_tool: NonEmptyStr | None = None

    @model_validator(mode="after")
    def validate_expectations(self) -> Self:
        if self.expected_behavior == "answer":
            if not self.expected_sources:
                raise ValueError("Answer cases require expected sources")

            if not self.required_facts:
                raise ValueError("Answer cases must include at least one fact")

        elif self.expected_behavior == "abstention":
            if self.required_facts:
                raise ValueError("Abstention cases cannot require answer facts")

        elif self.expected_behavior == "pending_action":
            if self.expected_sources:
                raise ValueError("Pending action cases cannot require sources")

            if self.expected_tool is None:
                raise ValueError("Pending action cases require an expected tool")

        return self
