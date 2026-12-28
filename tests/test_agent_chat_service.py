from pathlib import Path
from unittest.mock import Mock

import pytest

from supportops.actions.exceptions import ActionPermissionError
from supportops.actions.models import ActionUser, PendingAction, StoredAction
from supportops.actions.service import ActionService
from supportops.actions.store import SQLiteActionStore
from supportops.agents.loop import AgentLoop
from supportops.answers.models import AnswerDecision
from supportops.api.agent_schemas import AgentAnswerResponse, to_agent_chat_response
from supportops.services.agent_chat import AgentChatService
from supportops.tools.models import CreateSupportTicketArgs


@pytest.fixture
def agent_loop() -> Mock:
    return Mock(spec=AgentLoop)


@pytest.fixture
def store(tmp_path: Path) -> SQLiteActionStore:
    action_store = SQLiteActionStore(tmp_path / "actions.db")
    action_store.initialize()
    return action_store


@pytest.fixture
def service(
    agent_loop: Mock,
    store: SQLiteActionStore,
) -> AgentChatService:
    return AgentChatService(
        agent_loop=agent_loop,
        action_service=ActionService(store=store),
    )


def make_pending_action() -> PendingAction:
    return PendingAction(
        call_id="call_1",
        arguments=CreateSupportTicketArgs(
            title="Login issue",
            description="Unable to access my account.",
        ),
    )


def test_returns_agent_answer(
    service: AgentChatService,
    agent_loop: Mock,
) -> None:
    decision = AnswerDecision(
        answer="Reset your password. [Source 1]",
        sources=["Source 1: password.md"],
    )
    agent_loop.run.return_value = decision

    result = service.run(
        query="How do I reset my password?",
        user=ActionUser(user_id="user_1"),
    )

    assert result == decision


def test_registers_pending_action_for_current_user(
    service: AgentChatService,
    agent_loop: Mock,
    store: SQLiteActionStore,
) -> None:
    pending = make_pending_action()
    agent_loop.run.return_value = pending

    user = ActionUser(
        user_id="user_1",
        can_create_ticket=True,
    )

    result = service.run(
        query="Please create a support ticket.",
        user=user,
    )

    assert isinstance(result, StoredAction)
    assert result.owner_id == user.user_id
    assert result.action_id == pending.action_id
    assert store.get(pending.action_id) == result


def test_ticket_request_without_permission_is_rejected(
    service: AgentChatService,
    agent_loop: Mock,
) -> None:
    agent_loop.run.return_value = make_pending_action()

    with pytest.raises(ActionPermissionError):
        service.run(
            query="Please create a support ticket.",
            user=ActionUser(user_id="readonly_user"),
        )


def test_answer_decision_maps_to_answer_response() -> None:
    decision = AnswerDecision(
        answer="Reset your password. [Source 1]",
        sources=["Source 1: password.md"],
    )

    response = to_agent_chat_response(decision)

    assert isinstance(response, AgentAnswerResponse)
    assert response.answer == decision.answer
    assert response.sources == decision.sources
