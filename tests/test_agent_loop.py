import json
from unittest.mock import Mock

import pytest

from supportops.actions.models import PendingAction
from supportops.agents.loop import AgentLoop
from supportops.agents.models import (
    AgentFinalAnswer,
    AgentStep,
    AgentToolOutput,
    AgentToolRequest,
)
from supportops.answers.models import AnswerDecision
from supportops.answers.validator import AnswerValidator
from supportops.context.builder import ContextBuilder
from supportops.prompts.builder import PromptBuilder
from supportops.prompts.models import PromptResult
from supportops.services.exceptions import RetrievalError
from supportops.services.retrieval import RetrievalService
from supportops.storage.models import SearchHit
from supportops.tools.calls import CREATE_SUPPORT_TICKET_NAME
from supportops.tools.exceptions import ToolExecutionError, ToolValidationError
from supportops.tools.knowledge_search import KnowledgeSearchTool
from supportops.tools.models import ToolCall
from tests.factories import make_hit, make_llm_result


class FakeAgentProvider:
    def __init__(self, *steps: AgentStep) -> None:
        self._steps = iter(steps)
        self.outputs: list[AgentToolOutput] = []

    def start(self, prompt: PromptResult) -> AgentStep:
        return next(self._steps)

    def continue_with_tool_output(
        self,
        request: AgentToolRequest,
        output: AgentToolOutput,
    ) -> AgentStep:
        assert output.call_id == request.call.call_id

        self.outputs.append(output)

        return next(self._steps)


def search(query: str, call_id: str = "call_1") -> AgentToolRequest:
    return AgentToolRequest(
        call=ToolCall(
            call_id=call_id,
            name="search_knowledge_base",
            arguments=json.dumps({"query": query}),
        ),
        continuation="opaque-test-state",
        model="test-model",
        response_id=f"resp_{call_id}",
    )


def ticket(
    title: str = "Account recovery",
    description: str = "I cannot access my account.",
    call_id: str = "call_ticket",
) -> AgentToolRequest:
    return AgentToolRequest(
        call=ToolCall(
            call_id=call_id,
            name=CREATE_SUPPORT_TICKET_NAME,
            arguments=json.dumps(
                {
                    "title": title,
                    "description": description,
                }
            ),
        ),
        continuation="opaque-test-state",
        model="test-model",
        response_id=f"resp_{call_id}",
    )


def final(answer: str = "Reset your password. [Source 1]") -> AgentFinalAnswer:
    return AgentFinalAnswer(result=make_llm_result(answer, response_id="resp_final"))


def article(source: str, content: str) -> SearchHit:
    return make_hit(content, source=source, title="Support article", category="account")


def make_loop(
    provider: FakeAgentProvider, retrieval: Mock, *, max_steps: int = 4, max_tool_calls: int = 3
) -> AgentLoop:
    return AgentLoop(
        agent_provider=provider,
        search_tool=KnowledgeSearchTool(retrieval_service=retrieval),
        context_builder=ContextBuilder(encoding_name="o200k_base"),
        prompt_builder=PromptBuilder(),
        answer_validator=AnswerValidator(),
        max_steps=max_steps,
        max_tool_calls=max_tool_calls,
    )


@pytest.fixture
def retrieval() -> Mock:
    mock = Mock(spec=RetrievalService)
    mock.retrieve.return_value = []
    return mock


def test_final_answer_at_both_limits(retrieval: Mock) -> None:
    retrieval.retrieve.return_value = [article("password.md", "Reset your password.")]
    provider = FakeAgentProvider(search("reset"), final())
    loop = make_loop(provider, retrieval, max_steps=2, max_tool_calls=1)

    decision = loop.run("How do I reset my password?")

    assert isinstance(decision, AnswerDecision)

    assert decision.answer == "Reset your password. [Source 1]"
    assert decision.sources == ["Source 1: password.md"]
    assert decision.abstention_reason is None


def test_searches_send_only_new_sources(retrieval: Mock) -> None:
    first = article("password.md", "Reset your password.")
    second = article("recovery.md", "Verify your identity.")
    retrieval.retrieve.side_effect = [[first], [second, first]]
    provider = FakeAgentProvider(
        search("reset"),
        search("recovery", "call_2"),
        final("Reset your password [Source 1]. Verify your identity [Source 2]."),
    )

    decision = make_loop(provider, retrieval).run("How do I recover my account?")

    assert isinstance(decision, AnswerDecision)
    assert decision.sources == ["Source 1: password.md", "Source 2: recovery.md"]
    assert "[Source 1]" in provider.outputs[0].output
    assert "[Source 2]" in provider.outputs[1].output
    assert "[Source 1]" not in provider.outputs[1].output


def test_answer_without_search_abstains(retrieval: Mock) -> None:
    decision = make_loop(FakeAgentProvider(final()), retrieval).run("Password reset?")

    assert isinstance(decision, AnswerDecision)
    assert decision.abstention_reason == "no_context"
    assert decision.sources == []
    retrieval.retrieve.assert_not_called()


@pytest.mark.parametrize(
    "second_query,max_steps,max_tool_calls,reason",
    [
        ("  reset  ", 4, 3, "repeated_tool_call"),
        ("recovery", 2, 3, "step_limit_reached"),
        ("recovery", 4, 1, "tool_call_limit_reached"),
    ],
    ids=["normalized-repeat", "step-limit", "tool-limit"],
)
def test_stop_before_second_search(
    retrieval: Mock, second_query: str, max_steps: int, max_tool_calls: int, reason: str
) -> None:
    provider = FakeAgentProvider(search("reset"), search(second_query, "call_2"))
    loop = make_loop(provider, retrieval, max_steps=max_steps, max_tool_calls=max_tool_calls)

    decision = loop.run("How do I recover my account?")

    assert isinstance(decision, AnswerDecision)
    assert decision.abstention_reason == reason
    retrieval.retrieve.assert_called_once()
    assert len(provider.outputs) == 1


def test_retry_after_empty_search(retrieval: Mock) -> None:
    retrieval.retrieve.side_effect = [[], [article("password.md", "Reset your password.")]]
    provider = FakeAgentProvider(search("forgot"), search("reset", "call_2"), final())

    decision = make_loop(provider, retrieval).run("I forgot my password.")

    assert isinstance(decision, AnswerDecision)
    assert decision.sources == ["Source 1: password.md"]
    assert provider.outputs[0].output.strip()
    assert "[Source 1]" in provider.outputs[1].output


def test_failed_search_stops_loop(retrieval: Mock) -> None:
    retrieval.retrieve.side_effect = RetrievalError("Search unavailable")
    provider = FakeAgentProvider(search("reset"))

    with pytest.raises(ToolExecutionError):
        make_loop(provider, retrieval).run("Password reset?")

    assert provider.outputs == []


def test_runs_do_not_share_state(retrieval: Mock) -> None:
    retrieval.retrieve.side_effect = [
        [article("password.md", "Reset your password.")],
        [article("recovery.md", "Verify your identity.")],
    ]
    provider = FakeAgentProvider(
        search("help"),
        final(),
        search("help", "call_2"),
        final("Verify your identity. [Source 1]"),
    )
    loop = make_loop(provider, retrieval, max_steps=2, max_tool_calls=1)

    first = loop.run("First question")
    second = loop.run("Second question")

    assert isinstance(first, AnswerDecision)
    assert isinstance(second, AnswerDecision)
    assert first.sources == ["Source 1: password.md"]
    assert second.sources == ["Source 1: recovery.md"]
    assert "Reset your password." not in provider.outputs[1].output


def test_ticket_request_returns_pending_action(retrieval: Mock) -> None:
    provider = FakeAgentProvider(ticket())
    loop = make_loop(provider, retrieval)

    result = loop.run("Please create a ticket about my account.")

    assert isinstance(result, PendingAction)
    assert result.status == "pending"
    assert result.tool_name == CREATE_SUPPORT_TICKET_NAME
    assert result.call_id == "call_ticket"
    assert result.arguments.title == "Account recovery"
    assert result.arguments.description == "I cannot access my account."

    assert provider.outputs == []
    retrieval.retrieve.assert_not_called()


def test_ticket_request_after_search_stops_loop(retrieval: Mock) -> None:
    retrieval.retrieve.return_value = [
        article("recovery.md", "Contact support for account recovery.")
    ]

    provider = FakeAgentProvider(
        search("account recovery", "call_search"),
        ticket(call_id="call_ticket"),
    )

    result = make_loop(provider, retrieval).run(
        "Find recovery instructions and create a support ticket."
    )

    assert isinstance(result, PendingAction)
    assert result.call_id == "call_ticket"

    retrieval.retrieve.assert_called_once()

    assert len(provider.outputs) == 1
    assert provider.outputs[0].call_id == "call_search"
    assert "[Source 1]" in provider.outputs[0].output


def test_invalid_ticket_request_stops_loop(retrieval: Mock) -> None:
    provider = FakeAgentProvider(
        ticket(title="   "),
    )

    loop = make_loop(provider, retrieval)

    with pytest.raises(ToolValidationError):
        loop.run("Please create a support ticket.")

    assert provider.outputs == []
    retrieval.retrieve.assert_not_called()


def test_pending_actions_have_independent_identifiers(
    retrieval: Mock,
) -> None:
    provider = FakeAgentProvider(
        ticket(call_id="call_1"),
        ticket(call_id="call_2"),
    )

    loop = make_loop(provider, retrieval)

    first = loop.run("Create a support ticket.")
    second = loop.run("Create a support ticket.")

    assert isinstance(first, PendingAction)
    assert isinstance(second, PendingAction)

    assert first.action_id != second.action_id
    assert first.call_id == "call_1"
    assert second.call_id == "call_2"
