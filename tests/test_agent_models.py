import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from supportops.agents.models import (
    AgentFinalAnswer,
    AgentStep,
    AgentToolOutput,
    AgentToolRequest,
)
from supportops.llm.models import LLMResult
from supportops.tools.models import ToolCall

STEP_ADAPTER: TypeAdapter[AgentStep] = TypeAdapter(AgentStep)


def make_final_answer() -> AgentFinalAnswer:
    return AgentFinalAnswer(
        result=LLMResult(
            answer="Reset your password. [Source 1]",
            status="answered",
            model="test-model",
            response_id="resp_123",
        )
    )


def make_request() -> AgentToolRequest:
    return AgentToolRequest(
        call=ToolCall(
            call_id="call_123",
            name="search_knowledge_base",
            arguments='{"query":"password reset"}',
        ),
        continuation="  private-state-日本語  ",
        model="test-model",
        response_id="resp_123",
    )


def make_output() -> AgentToolOutput:
    return AgentToolOutput(
        call_id="call_123",
        output="  日本語の検索結果  ",
    )


@pytest.mark.parametrize(
    "instance,expected_kind",
    [
        (make_final_answer(), "final_answer"),
        (make_request(), "tool_call"),
    ],
    ids=["final-answer", "tool-call"],
)
def test_agent_step_discriminator(
    instance: AgentStep,
    expected_kind: str,
) -> None:
    step = STEP_ADAPTER.validate_python(instance.model_dump())

    assert step.kind == expected_kind
    assert type(step) is type(instance)
    assert step == instance


@pytest.mark.parametrize("kind", ["unknown", None])
def test_invalid_agent_step_discriminator(kind: str | None) -> None:
    data = make_request().model_dump()

    if kind is None:
        del data["kind"]
    else:
        data["kind"] = kind

    with pytest.raises(ValidationError):
        STEP_ADAPTER.validate_python(data)


def test_continuation_is_preserved_but_hidden_from_repr() -> None:
    request = make_request()

    assert request.continuation == "  private-state-日本語  "
    assert request.model_dump()["continuation"] == request.continuation
    assert request.usage is None

    assert "private-state" not in repr(request)
    assert "private-state" not in str(request)


def test_tool_output_preserves_original_data() -> None:
    result = make_output()

    assert result.call_id == "call_123"
    assert result.output == "  日本語の検索結果  "


@pytest.mark.parametrize(
    "instance,field,value",
    [
        (make_request(), "model", ""),
        (make_request(), "response_id", " resp_123"),
        (make_request(), "continuation", "   "),
        (make_request(), "continuation", b"state"),
        (make_output(), "call_id", "call_123 "),
        (make_output(), "output", "   "),
        (make_output(), "output", b"result"),
    ],
)
def test_invalid_agent_fields(
    instance: BaseModel,
    field: str,
    value: object,
) -> None:
    data = instance.model_dump()
    data[field] = value

    with pytest.raises(ValidationError) as exc_info:
        type(instance).model_validate(data)

    assert exc_info.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize(
    "instance",
    [make_final_answer(), make_request(), make_output()],
    ids=["final-answer", "tool-request", "tool-output"],
)
def test_agent_models_reject_extra_fields(instance: BaseModel) -> None:
    data = instance.model_dump()
    data["unexpected"] = True

    with pytest.raises(ValidationError) as exc_info:
        type(instance).model_validate(data)

    assert exc_info.value.errors()[0]["loc"] == ("unexpected",)


@pytest.mark.parametrize(
    "instance,field",
    [
        (make_final_answer(), "result"),
        (make_request(), "continuation"),
        (make_output(), "call_id"),
    ],
    ids=["final-answer", "tool-request", "tool-output"],
)
def test_agent_models_are_frozen(
    instance: BaseModel,
    field: str,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        setattr(instance, field, getattr(instance, field))

    assert exc_info.value.errors()[0]["type"] == "frozen_instance"
