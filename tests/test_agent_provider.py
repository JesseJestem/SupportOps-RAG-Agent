from typing import assert_type

import pytest

from supportops.agents.models import (
    AgentFinalAnswer,
    AgentStep,
    AgentToolOutput,
    AgentToolRequest,
)
from supportops.agents.provider import AgentProvider
from supportops.llm.models import LLMResult, TokenUsage
from supportops.prompts.models import PromptResult
from supportops.tools.models import ToolCall


def make_prompt() -> PromptResult:
    return PromptResult(
        developer_message="Answer using the knowledge base.",
        user_message="How can I reset my password?",
    )


def make_final_answer() -> AgentFinalAnswer:
    return AgentFinalAnswer(
        result=LLMResult(
            answer="Reset your password in account settings. [Source 1]",
            status="answered",
            model="test-model",
            response_id="resp_final",
            usage=TokenUsage(
                input_tokens=500,
                output_tokens=40,
                total_tokens=540,
            ),
        )
    )


def make_tool_request() -> AgentToolRequest:
    return AgentToolRequest(
        call=ToolCall(
            call_id="call_123",
            name="search_knowledge_base",
            arguments='{"query":"password reset"}',
        ),
        continuation="opaque-test-state",
        model="test-model",
        response_id="resp_tool",
        usage=TokenUsage(
            input_tokens=100,
            output_tokens=20,
            total_tokens=120,
        ),
    )


class FakeFinalAnswerProvider:
    def start(self, prompt: PromptResult) -> AgentStep:
        return make_final_answer()

    def continue_with_tool_output(
        self,
        request: AgentToolRequest,
        output: AgentToolOutput,
    ) -> AgentStep:
        raise AssertionError("Unexpected continuation")


class FakeToolCallingProvider:
    def __init__(self) -> None:
        self.received_prompt: PromptResult | None = None
        self.received_request: AgentToolRequest | None = None
        self.received_output: AgentToolOutput | None = None

    def start(self, prompt: PromptResult) -> AgentStep:
        self.received_prompt = prompt
        return make_tool_request()

    def continue_with_tool_output(
        self,
        request: AgentToolRequest,
        output: AgentToolOutput,
    ) -> AgentStep:
        self.received_request = request
        self.received_output = output
        return make_final_answer()


def start_agent(
    provider: AgentProvider,
    prompt: PromptResult,
) -> AgentStep:
    return provider.start(prompt)


def test_final_answer_provider_satisfies_protocol() -> None:
    provider: AgentProvider = FakeFinalAnswerProvider()

    step = start_agent(provider, make_prompt())

    assert isinstance(step, AgentFinalAnswer)
    assert step.kind == "final_answer"
    assert step.result.status == "answered"
    assert step.result.model == "test-model"
    assert step.result.response_id == "resp_final"


def test_tool_calling_provider_satisfies_protocol() -> None:
    provider: AgentProvider = FakeToolCallingProvider()

    step = start_agent(provider, make_prompt())

    assert isinstance(step, AgentToolRequest)
    assert step.kind == "tool_call"
    assert step.call.name == "search_knowledge_base"
    assert step.call.call_id == "call_123"
    assert step.continuation == "opaque-test-state"


def test_start_receives_original_prompt() -> None:
    provider = FakeToolCallingProvider()
    prompt = make_prompt()
    original = prompt.model_dump()

    start_agent(provider, prompt)

    assert provider.received_prompt is prompt
    assert prompt.model_dump() == original


def test_continue_with_tool_output() -> None:
    fake = FakeToolCallingProvider()
    provider: AgentProvider = fake

    first_step = provider.start(make_prompt())

    assert first_step.kind == "tool_call"

    output = AgentToolOutput(
        call_id=first_step.call.call_id,
        output='{"results":["Reset your password in account settings."]}',
    )

    final_step = provider.continue_with_tool_output(
        request=first_step,
        output=output,
    )

    assert fake.received_request is first_step
    assert fake.received_output is output

    assert fake.received_request.continuation == "opaque-test-state"
    assert fake.received_request.call.call_id == output.call_id

    assert final_step.kind == "final_answer"
    assert final_step.result.status == "answered"
    assert final_step.result.response_id == "resp_final"
    assert "[Source 1]" in final_step.result.answer


def test_continue_with_empty_search_results() -> None:
    fake = FakeToolCallingProvider()
    provider: AgentProvider = fake

    step = provider.start(make_prompt())

    assert step.kind == "tool_call"

    output = AgentToolOutput(
        call_id=step.call.call_id,
        output='{"results":[]}',
    )

    provider.continue_with_tool_output(
        request=step,
        output=output,
    )

    assert fake.received_output == output
    assert fake.received_output.output == '{"results":[]}'


def test_continue_preserves_original_data() -> None:
    provider: AgentProvider = FakeToolCallingProvider()

    request = make_tool_request()

    output = AgentToolOutput(
        call_id=request.call.call_id,
        output="  日本語の検索結果  ",
    )

    original_request = request.model_dump()
    original_output = output.model_dump()

    provider.continue_with_tool_output(
        request=request,
        output=output,
    )

    assert request.model_dump() == original_request
    assert output.model_dump() == original_output


@pytest.mark.parametrize(
    "provider",
    [
        FakeFinalAnswerProvider(),
        FakeToolCallingProvider(),
    ],
    ids=["final-answer", "tool-call"],
)
def test_agent_step_type_narrowing(provider: AgentProvider) -> None:
    step = provider.start(make_prompt())

    assert_type(step, AgentStep)

    if step.kind == "tool_call":
        assert_type(step, AgentToolRequest)
        assert_type(step.call, ToolCall)
        assert_type(step.continuation, str)
        assert_type(step.usage, TokenUsage | None)

        assert step.call.name == "search_knowledge_base"
        assert step.call.call_id == "call_123"

    else:
        assert_type(step, AgentFinalAnswer)
        assert_type(step.result, LLMResult)

        assert step.result.status == "answered"
        assert step.result.response_id == "resp_final"
