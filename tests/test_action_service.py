from pathlib import Path

import pytest

from supportops.actions.exceptions import (
    ActionNotFoundError,
    ActionPermissionError,
)
from supportops.actions.models import ActionUser, PendingAction
from supportops.actions.service import ActionService
from supportops.actions.store import SQLiteActionStore
from supportops.tools.models import CreateSupportTicketArgs


def clock() -> int:
    return 1000


@pytest.fixture
def store(tmp_path: Path) -> SQLiteActionStore:
    action_store = SQLiteActionStore(
        tmp_path / "actions.db",
        clock=clock,
    )
    action_store.initialize()
    return action_store


@pytest.fixture
def service(store: SQLiteActionStore) -> ActionService:
    return ActionService(
        store=store,
        ttl_seconds=300,
        clock=clock,
    )


@pytest.fixture
def user() -> ActionUser:
    return ActionUser(
        user_id="user_1",
        can_create_ticket=True,
    )


@pytest.fixture
def pending() -> PendingAction:
    return PendingAction(
        call_id="call_1",
        arguments=CreateSupportTicketArgs(
            title="Login issue",
            description="I cannot access my account.",
        ),
    )


def test_register_persists_action_with_owner_and_ttl(
    service: ActionService,
    store: SQLiteActionStore,
    pending: PendingAction,
    user: ActionUser,
) -> None:
    action = service.register(pending, user)

    assert action.action_id == pending.action_id
    assert action.owner_id == user.user_id
    assert action.call_id == pending.call_id
    assert action.arguments == pending.arguments
    assert action.status == "pending"
    assert action.created_at == 1000
    assert action.expires_at == 1300
    assert store.get(action.action_id) == action


def test_register_requires_permission(
    service: ActionService,
    store: SQLiteActionStore,
    pending: PendingAction,
) -> None:
    user = ActionUser(user_id="user_1")

    with pytest.raises(ActionPermissionError):
        service.register(pending, user)

    with pytest.raises(ActionNotFoundError):
        store.get(pending.action_id)


def test_confirm_after_permission_revocation_is_denied(
    service: ActionService,
    store: SQLiteActionStore,
    pending: PendingAction,
    user: ActionUser,
) -> None:
    action = service.register(pending, user)
    revoked_user = ActionUser(user_id=user.user_id)

    with pytest.raises(ActionPermissionError):
        service.confirm(action.action_id, revoked_user)

    assert store.get(action.action_id).status == "pending"


def test_executed_ticket_requires_current_permission(
    service: ActionService,
    pending: PendingAction,
    user: ActionUser,
) -> None:
    action = service.register(pending, user)
    service.confirm(action.action_id, user)

    revoked_user = ActionUser(user_id=user.user_id)

    with pytest.raises(ActionPermissionError):
        service.confirm(action.action_id, revoked_user)


def test_owner_can_cancel_after_permission_revocation(
    service: ActionService,
    pending: PendingAction,
    user: ActionUser,
) -> None:
    action = service.register(pending, user)
    revoked_user = ActionUser(user_id=user.user_id)

    cancelled = service.cancel(action.action_id, revoked_user)

    assert cancelled.status == "cancelled"


@pytest.mark.parametrize(
    "ttl_seconds,expected_error",
    [
        (0, ValueError),
        (True, TypeError),
    ],
)
def test_invalid_ttl_is_rejected(
    store: SQLiteActionStore,
    ttl_seconds: int,
    expected_error: type[Exception],
) -> None:
    with pytest.raises(expected_error):
        ActionService(store=store, ttl_seconds=ttl_seconds)
