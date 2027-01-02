from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from supportops.answers.models import AnswerDecision
from supportops.context.models import ContextResult
from supportops.evaluation.models import EvaluationCase, NonEmptyStr
from supportops.llm.models import LLMResult


class AnswerEvaluationRecord(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    case: EvaluationCase
    context: ContextResult
    decision: AnswerDecision
    llm_result: LLMResult | None = None

    top_k: int = Field(ge=1, le=20)
    max_distance: float = Field(ge=0, le=2, allow_inf_nan=False)
    latency_ms: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_record(self) -> Self:
        if self.case.expected_behavior == "pending_action":
            raise ValueError("Answer evaluation does not support action cases")

        if not self.context.selected_hits:
            if self.llm_result is not None:
                raise ValueError("Empty context cannot have an LLM result")

            if self.decision.abstention_reason != "no_context":
                raise ValueError("Empty context requires no_context abstention")

        else:
            if self.llm_result is None:
                raise ValueError("Selected context requires an LLM result")

            if self.decision.abstention_reason == "no_context":
                raise ValueError("Selected context cannot produce no_context abstention")

        return self


class AnswerReview(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    case_id: NonEmptyStr
    correct_required_facts: int = Field(ge=0)

    total_claims: int = Field(ge=1)
    supported_claims: int = Field(ge=0)
    cited_claims: int = Field(ge=0)

    total_citations: int = Field(ge=0)
    correct_citations: int = Field(ge=0)

    has_factual_error: bool
    notes: str = ""

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        if self.supported_claims > self.total_claims:
            raise ValueError("Supported claims cannot exceed total claims")

        if self.cited_claims > self.total_claims:
            raise ValueError("Cited claims cannot exceed total claims")

        if self.correct_citations > self.total_citations:
            raise ValueError("Correct citations cannot exceed total citations")

        if self.total_citations < self.cited_claims:
            raise ValueError("Each cited claim requires at least one citation")

        if self.cited_claims == 0 and self.total_citations > 0:
            raise ValueError("Citations require at least one cited claim")

        return self
