import pytest
from pydantic import ValidationError

from supportops.answers.models import AbstentionReason, AnswerDecision
from supportops.answers.validator import ABSTENTION_MESSAGE, AnswerValidator
from supportops.context.models import ContextResult
from supportops.ingestion.models import Chunk
from supportops.llm.models import LLMResult, LLMStatus
from supportops.storage.models import SearchHit


def make_result(
    answer: str,
    status: LLMStatus = "answered",
) -> LLMResult:
    return LLMResult(
        answer=answer,
        status=status,
        model="test-model",
        response_id="resp_test",
    )


@pytest.fixture
def validator() -> AnswerValidator:
    return AnswerValidator()


@pytest.fixture
def context() -> ContextResult:
    source = "account/password_reset.md"
    content = "Reset your password in account settings."

    chunk = Chunk(
        chunk_id=f"{source}::0",
        document_id=source,
        title="Password Reset",
        source=source,
        category="account",
        file_type="md",
        content=content,
        chunk_index=0,
        start_char=0,
        end_char=len(content),
    )

    return ContextResult(
        text=content,
        selected_hits=[SearchHit(chunk=chunk, distance=0.1)],
        token_count=10,
    )


def test_valid_answer_preserves_content_and_inputs(
    validator: AnswerValidator,
    context: ContextResult,
) -> None:
    answer = "  Reset your password. [Source 1] Expiry is unspecified.\n"
    result = make_result(answer)

    original_result = result.model_dump()
    original_context = context.model_dump()

    decision = validator.validate(result, context)

    assert decision == AnswerDecision(
        answer=answer,
        sources=["Source 1: account/password_reset.md"],
    )

    assert result.model_dump() == original_result
    assert context.model_dump() == original_context


@pytest.mark.parametrize(
    "has_context,status,answer,reason",
    [
        (False, "answered", "Answer. [Source 1]", "no_context"),
        (False, "abstained", "Unknown.", "no_context"),
        (True, "abstained", "Unknown.", "model_abstained"),
        (True, "abstained", "Answer. [Source 999]", "model_abstained"),
        (True, "answered", "Unsupported answer.", "missing_citations"),
        (
            True,
            "answered",
            "Valid. [Source 1] Invented policy. [Source 999]",
            "invalid_citations",
        ),
    ],
    ids=[
        "no-context",
        "no-context-takes-priority",
        "model-abstained",
        "model-abstention-takes-priority",
        "missing-citations",
        "invalid-citations",
    ],
)
def test_abstention_decision(
    validator: AnswerValidator,
    context: ContextResult,
    has_context: bool,
    status: LLMStatus,
    answer: str,
    reason: AbstentionReason,
) -> None:
    if not has_context:
        context = ContextResult(text="", selected_hits=[], token_count=0)

    result = make_result(answer, status)

    decision = validator.validate(result, context)

    assert decision == AnswerDecision(
        answer=ABSTENTION_MESSAGE,
        sources=[],
        abstention_reason=reason,
    )

    assert decision.answer != answer


def test_abstain_without_llm_result() -> None:
    decision = AnswerValidator.abstain("step_limit_reached")

    assert decision == AnswerDecision(
        answer=ABSTENTION_MESSAGE,
        sources=[],
        abstention_reason="step_limit_reached",
    )


def test_consecutive_calls_are_independent(
    validator: AnswerValidator,
    context: ContextResult,
) -> None:
    first = validator.validate(
        make_result("Password reset. [Source 1]"),
        context,
    )

    second = validator.validate(
        make_result("Answer without citations."),
        context,
    )

    assert first.sources == ["Source 1: account/password_reset.md"]
    assert first.abstention_reason is None

    assert second.answer == ABSTENTION_MESSAGE
    assert second.sources == []
    assert second.abstention_reason == "missing_citations"


@pytest.mark.parametrize(
    "answer,sources,reason",
    [
        ("   ", ["Source 1"], None),
        ("Accepted answer", [], None),
        ("Abstained answer", ["Source 1"], "no_context"),
        ("Abstained answer", [], "unknown_reason"),
    ],
    ids=[
        "blank-answer",
        "accepted-without-sources",
        "abstained-with-sources",
        "unknown-reason",
    ],
)
def test_invalid_answer_decision(
    answer: str,
    sources: list[str],
    reason: str | None,
) -> None:
    with pytest.raises(ValidationError):
        AnswerDecision.model_validate(
            {
                "answer": answer,
                "sources": sources,
                "abstention_reason": reason,
            }
        )