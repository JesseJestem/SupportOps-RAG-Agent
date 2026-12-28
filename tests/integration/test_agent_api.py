from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from supportops.actions.models import PendingAction
from supportops.actions.service import ActionService
from supportops.actions.store import SQLiteActionStore
from supportops.agents.loop import AgentLoop
from supportops.answers.models import AnswerDecision
from supportops.answers.validator import AnswerValidator
from supportops.bootstrap import AppServices
from supportops.config import AppConfig
from supportops.llm.exceptions import LLMRequestError, LLMResponseError
from supportops.main import create_app
from supportops.services.agent_chat import AgentChatService
from supportops.services.chat import ChatService
from supportops.tools.exceptions import ToolExecutionError, ToolValidationError
from supportops.tools.models import CreateSupportTicketArgs

DEMO_HEADERS = {"Authorization": "Bearer test-demo-token"}
READONLY_HEADERS = {"Authorization": "Bearer test-readonly-token"}


@pytest.fixture
def agent_loop() -> Mock:
    return Mock(spec=AgentLoop)


@pytest.fixture
def agent_client(
    tmp_path: Path,
    agent_loop: Mock,
) -> Iterator[TestClient]:
    config = AppConfig(
        demo_token=SecretStr("test-demo-token"),
        readonly_token=SecretStr("test-readonly-token"),
        actions_db_path=tmp_path / "actions.db",
    )

    store = SQLiteActionStore(db_path=config.actions_db_path)
    store.initialize()

    actions = ActionService(store=store)

    services = AppServices(
        chat=Mock(spec=ChatService),
        agent_chat=AgentChatService(
            agent_loop=agent_loop,
            action_service=actions,
        ),
        actions=actions,
    )

    app = create_app(
        config=config,
        service_factory=lambda _: nullcontext(services),
    )

    with TestClient(app) as client:
        yield client


def make_pending_action() -> PendingAction:
    return PendingAction(
        call_id="call_1",
        arguments=CreateSupportTicketArgs(
            title="Password reset",
            description="Unable to reset my password.",
        ),
    )


def test_agent_returns_grounded_answer(
    agent_client: TestClient,
    agent_loop: Mock,
) -> None:
    agent_loop.run.return_value = AnswerDecision(
        answer="Reset your password. [Source 1]",
        sources=["Source 1: password.md"],
    )

    response = agent_client.post(
        "/agent/chat",
        headers=DEMO_HEADERS,
        json={"message": "How do I reset my password?"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "kind": "answer",
        "answer": "Reset your password. [Source 1]",
        "sources": ["Source 1: password.md"],
    }


def test_agent_returns_abstention(
    agent_client: TestClient,
    agent_loop: Mock,
) -> None:
    decision = AnswerValidator.abstain("no_context")
    agent_loop.run.return_value = decision

    response = agent_client.post(
        "/agent/chat",
        headers=DEMO_HEADERS,
        json={"message": "Unknown question"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "kind": "abstention",
        "answer": decision.answer,
        "sources": [],
    }


def test_agent_returns_pending_action(
    agent_client: TestClient,
    agent_loop: Mock,
) -> None:
    pending = make_pending_action()
    agent_loop.run.return_value = pending

    response = agent_client.post(
        "/agent/chat",
        headers=DEMO_HEADERS,
        json={"message": "Create a support ticket."},
    )

    assert response.status_code == 200

    data = response.json()

    assert data == {
        "kind": "pending_action",
        "action_id": str(pending.action_id),
        "tool_name": "create_support_ticket",
        "title": pending.arguments.title,
        "description": pending.arguments.description,
        "expires_at": data["expires_at"],
    }
    assert data["expires_at"] > 0


def test_confirm_action_is_idempotent(
    agent_client: TestClient,
    agent_loop: Mock,
) -> None:
    pending = make_pending_action()
    agent_loop.run.return_value = pending

    preview = agent_client.post(
        "/agent/chat",
        headers=DEMO_HEADERS,
        json={"message": "Create a support ticket."},
    )

    assert preview.status_code == 200

    action_id = preview.json()["action_id"]
    url = f"/actions/{action_id}/confirm"

    first = agent_client.post(url, headers=DEMO_HEADERS)
    second = agent_client.post(url, headers=DEMO_HEADERS)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()

    ticket = first.json()

    assert ticket["kind"] == "ticket_created"
    assert ticket["action_id"] == action_id
    assert ticket["ticket_id"]
    assert ticket["title"] == pending.arguments.title
    assert ticket["description"] == pending.arguments.description


def test_cancelled_action_cannot_be_confirmed(
    agent_client: TestClient,
    agent_loop: Mock,
) -> None:
    agent_loop.run.return_value = make_pending_action()

    preview = agent_client.post(
        "/agent/chat",
        headers=DEMO_HEADERS,
        json={"message": "Create a support ticket."},
    )

    assert preview.status_code == 200

    action_id = preview.json()["action_id"]

    cancelled = agent_client.post(
        f"/actions/{action_id}/cancel",
        headers=DEMO_HEADERS,
    )

    assert cancelled.status_code == 200
    assert cancelled.json() == {
        "kind": "action_cancelled",
        "action_id": action_id,
    }

    confirmed = agent_client.post(
        f"/actions/{action_id}/confirm",
        headers=DEMO_HEADERS,
    )

    assert confirmed.status_code == 409


@pytest.mark.parametrize(
    "path",
    [
        "/agent/chat",
        "/actions/550e8400-e29b-41d4-a716-446655440000/confirm",
        "/actions/550e8400-e29b-41d4-a716-446655440000/cancel",
    ],
)
def test_agent_endpoints_require_authentication(
    agent_client: TestClient,
    path: str,
) -> None:
    if path == "/agent/chat":
        response = agent_client.post(path, json={"message": "Hello"})
    else:
        response = agent_client.post(path)

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_readonly_user_cannot_register_action(
    agent_client: TestClient,
    agent_loop: Mock,
) -> None:
    agent_loop.run.return_value = make_pending_action()

    response = agent_client.post(
        "/agent/chat",
        headers=READONLY_HEADERS,
        json={"message": "Create a support ticket."},
    )

    assert response.status_code == 403
    assert "action_id" not in response.json()


def test_user_cannot_cancel_another_users_action(
    agent_client: TestClient,
    agent_loop: Mock,
) -> None:
    agent_loop.run.return_value = make_pending_action()

    preview = agent_client.post(
        "/agent/chat",
        headers=DEMO_HEADERS,
        json={"message": "Create a support ticket."},
    )

    assert preview.status_code == 200
    action_id = preview.json()["action_id"]

    forbidden = agent_client.post(
        f"/actions/{action_id}/cancel",
        headers=READONLY_HEADERS,
    )

    assert forbidden.status_code == 404

    confirmed = agent_client.post(
        f"/actions/{action_id}/confirm",
        headers=DEMO_HEADERS,
    )

    assert confirmed.status_code == 200


@pytest.mark.parametrize("operation", ["confirm", "cancel"])
def test_action_rejects_request_body(
    agent_client: TestClient,
    agent_loop: Mock,
    operation: str,
) -> None:
    pending = make_pending_action()
    agent_loop.run.return_value = pending

    preview = agent_client.post(
        "/agent/chat",
        headers=DEMO_HEADERS,
        json={"message": "Create a support ticket."},
    )

    assert preview.status_code == 200
    action_id = preview.json()["action_id"]

    response = agent_client.post(
        f"/actions/{action_id}/{operation}",
        headers=DEMO_HEADERS,
        json={
            "description": "Modified description",
            "user_id": "another_user",
            "can_create_ticket": True,
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "error,expected_status",
    [
        (LLMRequestError, 503),
        (LLMResponseError, 502),
        (ToolExecutionError, 503),
        (ToolValidationError, 502),
    ],
)
def test_agent_translates_upstream_errors(
    agent_client: TestClient,
    agent_loop: Mock,
    error: type[Exception],
    expected_status: int,
) -> None:
    agent_loop.run.side_effect = error("Sensitive internal information")

    response = agent_client.post(
        "/agent/chat",
        headers=DEMO_HEADERS,
        json={"message": "How do I reset my password?"},
    )

    assert response.status_code == expected_status
    assert "Sensitive internal information" not in response.text
