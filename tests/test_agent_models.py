from typing import Any

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from supportops.agents.models import (
    AgentFinalAnswer,
    AgentStep,
    AgentToolOutput,
    AgentToolRequest,
)
from supportops.llm.models import LLMResult, LLMStatus, TokenUsage
from supportops.tools.models import ToolCall

STEP_ADAPTER: TypeAdapter[AgentStep] = TypeAdapter(AgentStep)


def make_usage() -> TokenUsage:
    return TokenUsage(
        input_tokens=500,
        output_tokens=40,
        total_tokens=540,
    )


def make_result(status: LLMStatus = "answered") -> LLMResult:
    return LLMResult(
        answer=(
            "Reset your password in account settings. [Source 1]"
            if status == "answered"
            else "I do not have enough information."
        ),
        status=status,
        model="test-model",
        response_id="resp_123",
        usage=make_usage(),
    )


def make_call() -> ToolCall:
    return ToolCall(
        call_id="call_123",
        name="search_knowledge_base",
        arguments='{"query":"password reset"}',
    )


def make_request() -> AgentToolRequest:
    return AgentToolRequest(
        call=make_call(),
        continuation="opaque-provider-state",
        model="test-model",
        response_id="resp_123",
        usage=make_usage(),
    )


def make_output() -> AgentToolOutput:
    return AgentToolOutput(
        call_id="call_123",
        output='{"results":[]}',
    )


@pytest.mark.parametrize("status", ["answered", "abstained"])
def test_valid_final_answer(status: LLMStatus) -> None:
    result = make_result(status)

    step = AgentFinalAnswer(result=result)

    assert step.kind == "final_answer"
    assert step.result == result
    assert step.result.status == status
    assert step.result.usage == make_usage()


def test_final_answer_serialization() -> None:
    result = make_result()
    step = AgentFinalAnswer(result=result)

    assert step.model_dump() == {
        "kind": "final_answer",
        "result": result.model_dump(),
    }


def test_final_answer_requires_result() -> None:
    with pytest.raises(ValidationError) as error:
        AgentFinalAnswer.model_validate({})

    assert error.value.errors()[0]["loc"] == ("result",)
    assert error.value.errors()[0]["type"] == "missing"


@pytest.mark.parametrize("kind", ["tool_call", "unknown", "", None, 123])
def test_invalid_final_answer_kind(kind: object) -> None:
    with pytest.raises(ValidationError) as error:
        AgentFinalAnswer.model_validate(
            {
                "kind": kind,
                "result": make_result(),
            }
        )

    assert error.value.errors()[0]["loc"] == ("kind",)


def test_valid_tool_request() -> None:
    request = make_request()

    assert request.kind == "tool_call"
    assert request.call == make_call()
    assert request.call.call_id == "call_123"
    assert request.call.name == "search_knowledge_base"
    assert request.continuation == "opaque-provider-state"
    assert request.model == "test-model"
    assert request.response_id == "resp_123"
    assert request.usage == make_usage()


def test_tool_request_without_usage() -> None:
    request = AgentToolRequest(
        call=make_call(),
        continuation="opaque-state",
        model="test-model",
        response_id="resp_123",
    )

    assert request.usage is None


def test_tool_request_with_explicit_none_usage() -> None:
    request = AgentToolRequest(
        call=make_call(),
        continuation="opaque-state",
        model="test-model",
        response_id="resp_123",
        usage=None,
    )

    assert request.usage is None


@pytest.mark.parametrize("kind", ["final_answer", "unknown", "", None, 123])
def test_invalid_tool_request_kind(kind: object) -> None:
    data = make_request().model_dump()
    data["kind"] = kind

    with pytest.raises(ValidationError) as error:
        AgentToolRequest.model_validate(data)

    assert error.value.errors()[0]["loc"] == ("kind",)


@pytest.mark.parametrize(
    "field",
    ["call", "continuation", "model", "response_id"],
)
def test_missing_tool_request_fields(field: str) -> None:
    data = make_request().model_dump()
    del data[field]

    with pytest.raises(ValidationError) as error:
        AgentToolRequest.model_validate(data)

    assert error.value.errors()[0]["loc"] == (field,)
    assert error.value.errors()[0]["type"] == "missing"


@pytest.mark.parametrize("field", ["model", "response_id"])
@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "\n\t",
        " leading",
        "trailing ",
        " both ",
        "\nidentifier",
        "identifier\t",
        None,
        123,
        True,
        b"identifier",
        [],
        {},
    ],
)
def test_invalid_tool_request_identifiers(
    field: str,
    value: object,
) -> None:
    data = make_request().model_dump()
    data[field] = value

    with pytest.raises(ValidationError) as error:
        AgentToolRequest.model_validate(data)

    assert error.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize(
    "value",
    ["", "   ", "\n\t", None, 123, True, b"state", [], {}],
)
def test_invalid_continuation(value: object) -> None:
    data = make_request().model_dump()
    data["continuation"] = value

    with pytest.raises(ValidationError) as error:
        AgentToolRequest.model_validate(data)

    assert error.value.errors()[0]["loc"] == ("continuation",)


@pytest.mark.parametrize(
    "continuation",
    [
        "opaque-state",
        "  opaque-state  ",
        "\nstate\t",
        "not-json",
        "{broken-json",
        '{"response_id":"resp_123"}',
        "日本語の状態",
        "[]",
        "{}",
    ],
)
def test_continuation_preserved_exactly(continuation: str) -> None:
    request = AgentToolRequest(
        call=make_call(),
        continuation=continuation,
        model="test-model",
        response_id="resp_123",
    )

    assert request.continuation == continuation
    assert request.model_dump()["continuation"] == continuation


def test_continuation_hidden_from_repr() -> None:
    request = AgentToolRequest(
        call=make_call(),
        continuation="private-test-continuation",
        model="test-model",
        response_id="resp_123",
    )

    assert "private-test-continuation" not in repr(request)
    assert "private-test-continuation" not in str(request)
    assert request.model_dump()["continuation"] == "private-test-continuation"


def test_tool_request_reuses_tool_call_validation() -> None:
    data = make_request().model_dump()
    data["call"]["call_id"] = " invalid "

    with pytest.raises(ValidationError) as error:
        AgentToolRequest.model_validate(data)

    assert error.value.errors()[0]["loc"] == ("call", "call_id")


def test_tool_request_reuses_token_usage_validation() -> None:
    data = make_request().model_dump()
    data["usage"]["total_tokens"] = 999

    with pytest.raises(ValidationError) as error:
        AgentToolRequest.model_validate(data)

    assert error.value.errors()[0]["loc"] == ("usage",)


def test_valid_tool_output() -> None:
    output = make_output()

    assert output.call_id == "call_123"
    assert output.output == '{"results":[]}'

    assert output.model_dump() == {
        "call_id": "call_123",
        "output": '{"results":[]}',
    }


@pytest.mark.parametrize(
    "call_id",
    [
        "",
        "   ",
        "\n\t",
        " call_123",
        "call_123 ",
        "\ncall_123",
        "call_123\t",
        None,
        123,
        True,
        b"call_123",
        [],
        {},
    ],
)
def test_invalid_tool_output_call_id(call_id: object) -> None:
    with pytest.raises(ValidationError) as error:
        AgentToolOutput.model_validate(
            {
                "call_id": call_id,
                "output": "[]",
            }
        )

    assert error.value.errors()[0]["loc"] == ("call_id",)


@pytest.mark.parametrize(
    "output",
    ["", "   ", "\n\t", None, 123, True, b"result", [], {}],
)
def test_invalid_tool_output(output: object) -> None:
    with pytest.raises(ValidationError) as error:
        AgentToolOutput.model_validate(
            {
                "call_id": "call_123",
                "output": output,
            }
        )

    assert error.value.errors()[0]["loc"] == ("output",)


@pytest.mark.parametrize(
    "output",
    [
        "[]",
        "{}",
        '{"results":[]}',
        "plain text",
        "  result  ",
        "\nresult\t",
        "パスワードを再設定してください。",
        "Відновлення пароля",
        '{"answer":"日本語"}',
        "{broken-json",
    ],
)
def test_tool_output_preserved_exactly(output: str) -> None:
    result = AgentToolOutput(
        call_id="call_123",
        output=output,
    )

    assert result.output == output
    assert result.model_dump()["output"] == output


@pytest.mark.parametrize("field", ["call_id", "output"])
def test_missing_tool_output_fields(field: str) -> None:
    data = make_output().model_dump()
    del data[field]

    with pytest.raises(ValidationError) as error:
        AgentToolOutput.model_validate(data)

    assert error.value.errors()[0]["loc"] == (field,)
    assert error.value.errors()[0]["type"] == "missing"


@pytest.mark.parametrize(
    "instance",
    [
        AgentFinalAnswer(result=make_result()),
        make_request(),
        make_output(),
    ],
    ids=["final-answer", "tool-request", "tool-output"],
)
def test_extra_fields_forbidden(instance: BaseModel) -> None:
    data = instance.model_dump()
    data["unexpected"] = "unexpected-value"

    with pytest.raises(ValidationError) as error:
        type(instance).model_validate(data)

    assert error.value.errors()[0]["loc"] == ("unexpected",)
    assert error.value.errors()[0]["type"] == "extra_forbidden"


@pytest.mark.parametrize(
    ("instance", "field", "value"),
    [
        (AgentFinalAnswer(result=make_result()), "kind", "tool_call"),
        (AgentFinalAnswer(result=make_result()), "result", make_result("abstained")),
        (make_request(), "continuation", "changed"),
        (make_request(), "response_id", "resp_changed"),
        (make_request(), "model", "changed-model"),
        (make_output(), "call_id", "call_changed"),
        (make_output(), "output", "changed"),
    ],
)
def test_agent_models_are_frozen(
    instance: BaseModel,
    field: str,
    value: object,
) -> None:
    original = instance.model_dump()

    with pytest.raises(ValidationError) as error:
        setattr(instance, field, value)

    assert error.value.errors()[0]["type"] == "frozen_instance"
    assert instance.model_dump() == original


def test_agent_step_final_answer_discriminator() -> None:
    original = AgentFinalAnswer(result=make_result())

    step = STEP_ADAPTER.validate_python(original.model_dump())

    assert isinstance(step, AgentFinalAnswer)
    assert step.kind == "final_answer"
    assert step == original


def test_agent_step_tool_request_discriminator() -> None:
    original = make_request()

    step = STEP_ADAPTER.validate_python(original.model_dump())

    assert isinstance(step, AgentToolRequest)
    assert step.kind == "tool_call"
    assert step == original


@pytest.mark.parametrize("kind", ["unknown", "final", "request", "", None, 123])
def test_unknown_agent_step_discriminator(kind: object) -> None:
    data = make_request().model_dump()
    data["kind"] = kind

    with pytest.raises(ValidationError) as error:
        STEP_ADAPTER.validate_python(data)

    assert error.value.errors()[0]["type"] == "union_tag_invalid"


@pytest.mark.parametrize(
    "instance",
    [
        AgentFinalAnswer(result=make_result()),
        make_request(),
    ],
    ids=["final-answer", "tool-request"],
)
def test_missing_agent_step_discriminator(instance: AgentStep) -> None:
    data = instance.model_dump()
    del data["kind"]

    with pytest.raises(ValidationError) as error:
        STEP_ADAPTER.validate_python(data)

    assert error.value.errors()[0]["type"] == "union_tag_not_found"


def test_tool_output_is_not_an_agent_step() -> None:
    data = make_output().model_dump()

    with pytest.raises(ValidationError) as error:
        STEP_ADAPTER.validate_python(data)

    assert error.value.errors()[0]["type"] == "union_tag_not_found"


@pytest.mark.parametrize(
    "instance",
    [
        AgentFinalAnswer(result=make_result()),
        AgentFinalAnswer(result=make_result("abstained")),
        make_request(),
    ],
    ids=["answered", "abstained", "tool-request"],
)
def test_agent_step_json_round_trip(instance: AgentStep) -> None:
    serialized = STEP_ADAPTER.dump_json(instance)

    restored = STEP_ADAPTER.validate_json(serialized)

    assert type(restored) is type(instance)
    assert restored == instance
    assert restored.model_dump() == instance.model_dump()


def test_tool_output_json_round_trip() -> None:
    original = AgentToolOutput(
        call_id="call_123",
        output='  {"results":["日本語","Українська"]}  ',
    )

    serialized = original.model_dump_json()
    restored = AgentToolOutput.model_validate_json(serialized)

    assert restored == original
    assert restored.output == original.output


def test_agent_step_schema_discriminator() -> None:
    schema: dict[str, Any] = STEP_ADAPTER.json_schema()

    assert schema["discriminator"]["propertyName"] == "kind"
    assert set(schema["discriminator"]["mapping"]) == {
        "final_answer",
        "tool_call",
    }
