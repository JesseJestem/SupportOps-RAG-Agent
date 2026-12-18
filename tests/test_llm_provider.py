import pytest
from pydantic import ValidationError

from supportops.llm.exceptions import (
    LLMError,
    LLMIncompleteResponseError,
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
)
from supportops.llm.models import (
    GeneratedAnswer,
    LLMResult,
    TokenUsage,
)
from supportops.llm.provider import LLMProvider
from supportops.prompts.models import PromptResult


def test_generated_answer_preserves_text() -> None:
    answer = "  Reset your password. [Source 1]\n"

    result = GeneratedAnswer(
        answer=answer,
        status="answered",
    )

    assert result.answer == answer
    assert result.status == "answered"


@pytest.mark.parametrize(
    "answer",
    ["", "   ", "\n\t"],
)
def test_generated_answer_rejects_blank_text(
    answer: str,
) -> None:
    with pytest.raises(ValidationError):
        GeneratedAnswer(
            answer=answer,
            status="answered",
        )


@pytest.mark.parametrize(
    "answer",
    [123, True, None, [], {}, b"Answer"],
)
def test_generated_answer_rejects_invalid_type(
    answer: object,
) -> None:
    with pytest.raises(ValidationError):
        GeneratedAnswer.model_validate(
            {
                "answer": answer,
                "status": "answered",
            }
        )


def test_generated_answer_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        GeneratedAnswer.model_validate(
            {
                "answer": "Valid answer",
                "status": "answered",
                "extra": True,
            }
        )


def test_generated_answer_requires_answer_field() -> None:
    with pytest.raises(ValidationError):
        GeneratedAnswer.model_validate(
            {
                "status": "answered",
            }
        )


def test_generated_answer_json_schema() -> None:
    schema = GeneratedAnswer.model_json_schema()

    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False

    assert set(schema["required"]) == {
        "answer",
        "status",
    }

    assert set(schema["properties"]) == {
        "answer",
        "status",
    }

    assert schema["properties"]["answer"]["type"] == "string"
    assert schema["properties"]["status"]["type"] == "string"

    assert set(schema["properties"]["status"]["enum"]) == {
        "answered",
        "abstained",
    }


@pytest.mark.parametrize(
    "status",
    ["answered", "abstained"],
)
def test_valid_generated_answer_status(
    status: str,
) -> None:
    result = GeneratedAnswer.model_validate(
        {
            "answer": "Example answer",
            "status": status,
        }
    )

    assert result.status == status


@pytest.mark.parametrize(
    "status",
    [
        "",
        "success",
        "refused",
        "ANSWERED",
        " answered ",
        True,
        1,
        None,
    ],
)
def test_invalid_generated_answer_status(
    status: object,
) -> None:
    with pytest.raises(ValidationError):
        GeneratedAnswer.model_validate(
            {
                "answer": "Example answer",
                "status": status,
            }
        )


def test_generated_answer_requires_status() -> None:
    with pytest.raises(ValidationError):
        GeneratedAnswer.model_validate(
            {
                "answer": "Example answer",
            }
        )


@pytest.mark.parametrize(
    ("input_tokens", "output_tokens", "total_tokens"),
    [
        (100, 20, 120),
        (0, 0, 0),
        (100, 0, 100),
        (0, 20, 20),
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

    assert usage.input_tokens == input_tokens
    assert usage.output_tokens == output_tokens
    assert usage.total_tokens == total_tokens


@pytest.mark.parametrize(
    "field",
    [
        "input_tokens",
        "output_tokens",
        "total_tokens",
    ],
)
@pytest.mark.parametrize(
    "value",
    [-1, True, False, 1.5, "100", None],
)
def test_invalid_token_usage_fields(
    field: str,
    value: object,
) -> None:
    data: dict[str, object] = {
        "input_tokens": 100,
        "output_tokens": 20,
        "total_tokens": 120,
    }

    data[field] = value

    with pytest.raises(ValidationError):
        TokenUsage.model_validate(data)


@pytest.mark.parametrize("total_tokens", [119, 121])
def test_inconsistent_total_tokens(
    total_tokens: int,
) -> None:
    with pytest.raises(ValidationError):
        TokenUsage(
            input_tokens=100,
            output_tokens=20,
            total_tokens=total_tokens,
        )


def test_valid_llm_result() -> None:
    usage = TokenUsage(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
    )

    result = LLMResult(
        answer="Reset your password. [Source 1]",
        status="answered",
        model="gpt-4o-mini-2024-07-18",
        response_id="resp_test",
        usage=usage,
    )

    assert result.answer == "Reset your password. [Source 1]"
    assert result.status == "answered"
    assert result.model == "gpt-4o-mini-2024-07-18"
    assert result.response_id == "resp_test"
    assert result.usage == usage


def test_llm_result_supports_missing_usage() -> None:
    result = LLMResult(
        answer="Valid answer",
        status="answered",
        model="gpt-4o-mini",
        response_id="resp_test",
        usage=None,
    )

    assert result.usage is None


@pytest.mark.parametrize(
    "field",
    ["answer", "model", "response_id"],
)
@pytest.mark.parametrize(
    "value",
    ["", "   ", "\n\t", None, 123],
)
def test_llm_result_rejects_invalid_strings(
    field: str,
    value: object,
) -> None:
    data: dict[str, object] = {
        "answer": "Valid answer",
        "status": "answered",
        "model": "gpt-4o-mini",
        "response_id": "resp_test",
        "usage": None,
    }

    data[field] = value

    with pytest.raises(ValidationError):
        LLMResult.model_validate(data)


def test_llm_result_rejects_invalid_usage() -> None:
    with pytest.raises(ValidationError):
        LLMResult.model_validate(
            {
                "answer": "Valid answer",
                "status": "answered",
                "model": "gpt-4o-mini",
                "response_id": "resp_test",
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "total_tokens": 999,
                },
            }
        )


@pytest.mark.parametrize(
    "status",
    ["answered", "abstained"],
)
def test_valid_llm_result_status(
    status: str,
) -> None:
    result = LLMResult.model_validate(
        {
            "answer": "Example answer",
            "status": status,
            "model": "gpt-4o-mini",
            "response_id": "resp_test",
        }
    )

    assert result.status == status


@pytest.mark.parametrize(
    "status",
    [
        "",
        "unknown",
        "success",
        "refused",
        "ANSWERED",
        " answered ",
        None,
        True,
        1,
    ],
)
def test_invalid_llm_result_status(
    status: object,
) -> None:
    with pytest.raises(ValidationError):
        LLMResult.model_validate(
            {
                "answer": "Example answer",
                "status": status,
                "model": "gpt-4o-mini",
                "response_id": "resp_test",
            }
        )


def test_llm_result_requires_status() -> None:
    with pytest.raises(ValidationError):
        LLMResult.model_validate(
            {
                "answer": "Example answer",
                "model": "gpt-4o-mini",
                "response_id": "resp_test",
            }
        )


def test_abstained_llm_result() -> None:
    result = LLMResult(
        answer="I do not have enough information.",
        status="abstained",
        model="gpt-4o-mini",
        response_id="resp_test",
    )

    assert result.status == "abstained"
    assert result.answer == "I do not have enough information."
    assert result.usage is None


class FakeLLMProvider:
    @property
    def model(self) -> str:
        return "fake-llm"

    def generate(
        self,
        prompt: PromptResult,
    ) -> LLMResult:
        return LLMResult(
            answer=prompt.user_message,
            status="answered",
            model=self.model,
            response_id="resp_fake",
            usage=None,
        )


def test_fake_provider_satisfies_protocol() -> None:
    provider: LLMProvider = FakeLLMProvider()

    prompt = PromptResult(
        developer_message="Developer instructions.",
        user_message="Test user message.",
    )

    result = provider.generate(prompt)

    assert provider.model == "fake-llm"
    assert result.answer == "Test user message."
    assert result.status == "answered"
    assert result.response_id == "resp_fake"


@pytest.mark.parametrize(
    "error_type",
    [
        LLMRequestError,
        LLMResponseError,
        LLMIncompleteResponseError,
        LLMRefusalError,
    ],
)
def test_llm_error_inheritance(
    error_type: type[LLMError],
) -> None:
    assert issubclass(error_type, LLMError)


def test_specific_response_error_inheritance() -> None:
    assert issubclass(
        LLMIncompleteResponseError,
        LLMResponseError,
    )

    assert issubclass(
        LLMRefusalError,
        LLMResponseError,
    )
