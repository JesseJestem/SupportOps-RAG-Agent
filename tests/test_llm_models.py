import pytest
from pydantic import ValidationError

from supportops.llm.models import GeneratedAnswer, LLMResult, TokenUsage


def test_generated_answer_preserves_original_text() -> None:
    answer = "  Reset your password. [Source 1]\n"

    result = GeneratedAnswer(answer=answer, status="answered")

    assert result.answer == answer
    assert result.status == "answered"


@pytest.mark.parametrize(
    "field,value",
    [
        ("answer", "   "),
        ("answer", b"Answer"),
        ("status", "refused"),
        ("extra", True),
    ],
)
def test_invalid_generated_answer(field: str, value: object) -> None:
    data: dict[str, object] = {
        "answer": "Valid answer",
        "status": "answered",
    }
    data[field] = value

    with pytest.raises(ValidationError) as exc_info:
        GeneratedAnswer.model_validate(data)

    assert exc_info.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize(
    "input_tokens,output_tokens,total_tokens",
    [
        (0, 0, 0),
        (100, 20, 120),
    ],
)
def test_valid_token_usage(
    input_tokens: int,
    output_tokens: int,
    total_tokens: int,
) -> None:
    usage = TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )

    assert usage.total_tokens == total_tokens


@pytest.mark.parametrize(
    "input_tokens,output_tokens,total_tokens",
    [
        (-1, 2, 1),
        (2, -1, 1),
        (True, 2, 3),
        (2, "1", 3),
        (2, 1, 3.0),
        (2, 1, 2),
        (2, 1, 4),
    ],
)
def test_invalid_token_usage(
    input_tokens: object,
    output_tokens: object,
    total_tokens: object,
) -> None:
    with pytest.raises(ValidationError):
        TokenUsage.model_validate(
            {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
            }
        )


def test_llm_result_supports_abstention_without_usage() -> None:
    result = LLMResult(
        answer="Insufficient information.",
        status="abstained",
        model="test-model",
        response_id="resp_test",
    )

    assert result.status == "abstained"
    assert result.usage is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("answer", "   "),
        ("model", "   "),
        ("response_id", "   "),
        ("status", "refused"),
    ],
)
def test_invalid_llm_result(field: str, value: object) -> None:
    data: dict[str, object] = {
        "answer": "Valid answer",
        "status": "answered",
        "model": "test-model",
        "response_id": "resp_test",
    }
    data[field] = value

    with pytest.raises(ValidationError) as exc_info:
        LLMResult.model_validate(data)

    assert exc_info.value.errors()[0]["loc"] == (field,)
