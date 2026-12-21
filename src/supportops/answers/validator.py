from supportops.answers.models import (
    AbstentionReason,
    AnswerDecision,
)
from supportops.citations.validator import (
    CitationValidationError,
    CitationValidator,
)
from supportops.context.models import ContextResult
from supportops.llm.models import LLMResult

ABSTENTION_MESSAGE = (
    "I don't have enough information in the knowledge base to answer this question reliably."
)


class AnswerValidator:
    def __init__(self) -> None:
        self._citation_validator = CitationValidator()

    @staticmethod
    def abstain(
        reason: AbstentionReason,
    ) -> AnswerDecision:
        return AnswerDecision(
            answer=ABSTENTION_MESSAGE,
            sources=[],
            abstention_reason=reason,
        )

    def validate(
        self,
        result: LLMResult,
        context: ContextResult,
    ) -> AnswerDecision:

        if not context.selected_hits:
            return self.abstain("no_context")

        if result.status == "abstained":
            return self.abstain("model_abstained")

        try:
            sources = self._citation_validator.validate(
                answer=result.answer,
                context=context,
            )
        except CitationValidationError:
            return self.abstain("invalid_citations")

        if not sources:
            return self.abstain("missing_citations")

        return AnswerDecision(answer=result.answer, sources=sources, abstention_reason=None)
