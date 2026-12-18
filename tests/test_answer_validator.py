import pytest
from pydantic import ValidationError

from supportops.answers.models import (
    AbstentionReason,
    AnswerDecision,
)
from supportops.answers.validator import AnswerValidator
from supportops.context.models import ContextResult
from supportops.ingestion.models import Chunk
from supportops.llm.models import LLMResult, LLMStatus
from supportops.storage.models import SearchHit

EXPECTED_ABSTENTION_MESSAGE = (
    "I don't have enough information in the knowledge base to answer this question reliably."
)


def make_result(
    answer: str,
    status: LLMStatus = "answered",
) -> LLMResult:
    return LLMResult(
        answer=answer,
        status=status,
        model="gpt-4o-mini",
        response_id="resp_test",
    )


@pytest.fixture
def validator() -> AnswerValidator:
    return AnswerValidator()


@pytest.fixture
def empty_context() -> ContextResult:
    return ContextResult(
        text="",
        selected_hits=[],
        token_count=0,
    )


@pytest.fixture
def context() -> ContextResult:
    content = "Reset your password in account settings."
    source = "account/password_reset.md"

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

    hit = SearchHit(
        chunk=chunk,
        distance=0.1,
    )

    return ContextResult(
        text=(
            "[Source 1]\n"
            "Title: Password Reset\n"
            f"Source: {source}\n"
            f"Chunk ID: {chunk.chunk_id}\n"
            f"Content:\n{content}"
        ),
        selected_hits=[hit],
        token_count=50,
    )


def assert_abstention(
    decision: AnswerDecision,
    reason: AbstentionReason,
) -> None:
    assert decision.answer == EXPECTED_ABSTENTION_MESSAGE
    assert decision.sources == []
    assert decision.abstention_reason == reason


def test_successful_answer(
    validator: AnswerValidator,
    context: ContextResult,
) -> None:
    result = make_result("Reset your password in account settings. [Source 1]")

    decision = validator.validate(result, context)

    assert isinstance(decision, AnswerDecision)
    assert decision.answer == result.answer
    assert decision.sources == [
        "Source 1: account/password_reset.md",
    ]
    assert decision.abstention_reason is None


def test_partial_answer(
    validator: AnswerValidator,
    context: ContextResult,
) -> None:
    answer = (
        "Reset your password in account settings. [Source 1] "
        "The available information does not specify "
        "the reset link expiration period."
    )

    decision = validator.validate(
        make_result(answer),
        context,
    )

    assert decision.answer == answer
    assert decision.abstention_reason is None
    assert len(decision.sources) == 1


def test_original_answer_preserved(
    validator: AnswerValidator,
    context: ContextResult,
) -> None:
    answer = "  Reset your password. [Source 1]\n"

    decision = validator.validate(
        make_result(answer),
        context,
    )

    assert decision.answer == answer


def test_model_abstained(
    validator: AnswerValidator,
    context: ContextResult,
) -> None:
    result = make_result(
        "I do not know the answer.",
        status="abstained",
    )

    decision = validator.validate(result, context)

    assert_abstention(decision, "model_abstained")


def test_model_abstained_with_citations(
    validator: AnswerValidator,
    context: ContextResult,
) -> None:
    result = make_result(
        "Potentially invalid answer. [Source 999]",
        status="abstained",
    )

    decision = validator.validate(result, context)

    assert_abstention(decision, "model_abstained")


def test_empty_context(
    validator: AnswerValidator,
    empty_context: ContextResult,
) -> None:
    result = make_result("Some answer. [Source 1]")

    decision = validator.validate(
        result,
        empty_context,
    )

    assert_abstention(decision, "no_context")


def test_empty_context_has_priority(
    validator: AnswerValidator,
    empty_context: ContextResult,
) -> None:
    result = make_result(
        "No information.",
        status="abstained",
    )

    decision = validator.validate(
        result,
        empty_context,
    )

    assert_abstention(decision, "no_context")


def test_missing_citations(
    validator: AnswerValidator,
    context: ContextResult,
) -> None:
    result = make_result("You can reset your password.")

    decision = validator.validate(result, context)

    assert_abstention(decision, "missing_citations")


@pytest.mark.parametrize(
    "answer",
    [
        "Fake information. [Source 999]",
        "Fake information. [Source 0]",
        "Fake information. [Source -1]",
        "Fake information. [Source 1",
        "Valid. [Source 1] Invalid. [Source 999]",
        "Invalid format. [source 1]",
    ],
)
def test_invalid_citations(
    validator: AnswerValidator,
    context: ContextResult,
    answer: str,
) -> None:
    decision = validator.validate(
        make_result(answer),
        context,
    )

    assert_abstention(decision, "invalid_citations")


def test_invalid_answer_not_leaked(
    validator: AnswerValidator,
    context: ContextResult,
) -> None:
    invalid_answer = "Invented policy: all subscriptions are free forever. [Source 999]"

    decision = validator.validate(
        make_result(invalid_answer),
        context,
    )

    assert decision.answer != invalid_answer
    assert "free forever" not in decision.answer
    assert decision.sources == []


def test_duplicate_citations_return_single_source(
    validator: AnswerValidator,
    context: ContextResult,
) -> None:
    result = make_result("First claim. [Source 1] Second claim. [Source 1]")

    decision = validator.validate(result, context)

    assert decision.sources == [
        "Source 1: account/password_reset.md",
    ]
    assert decision.abstention_reason is None


@pytest.mark.parametrize(
    "reason",
    [
        "no_context",
        "model_abstained",
        "missing_citations",
        "invalid_citations",
    ],
)
def test_abstain_without_llm_result(
    reason: AbstentionReason,
) -> None:
    decision = AnswerValidator.abstain(reason)

    assert_abstention(decision, reason)


def test_inputs_are_not_mutated(
    validator: AnswerValidator,
    context: ContextResult,
) -> None:
    result = make_result("Reset your password. [Source 1]")

    original_result = result.model_dump()
    original_context = context.model_dump()

    validator.validate(result, context)

    assert result.model_dump() == original_result
    assert context.model_dump() == original_context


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

    assert first.abstention_reason is None
    assert len(first.sources) == 1

    assert_abstention(second, "missing_citations")


@pytest.mark.parametrize(
    "payload",
    [
        {
            "answer": "",
            "sources": ["Source 1: document.md"],
        },
        {
            "answer": "   ",
            "sources": ["Source 1: document.md"],
        },
        {
            "answer": "Accepted answer",
            "sources": [],
            "abstention_reason": None,
        },
        {
            "answer": "Abstained answer",
            "sources": ["Source 1: document.md"],
            "abstention_reason": "no_context",
        },
        {
            "answer": "Abstained answer",
            "sources": [],
            "abstention_reason": "unknown_reason",
        },
    ],
)
def test_invalid_answer_decision(
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        AnswerDecision.model_validate(payload)
