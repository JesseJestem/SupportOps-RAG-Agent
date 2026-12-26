import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import pytest

from supportops.actions.exceptions import (
    ActionConflictError,
    ActionExpiredError,
    ActionNotFoundError,
    ActionStorageError,
)
from supportops.actions.models import ActionStatus, StoredAction, SupportTicket
from supportops.actions.store import SQLiteActionStore
from supportops.tools.models import CreateSupportTicketArgs


def make_action(status: ActionStatus = "pending") -> StoredAction:
    return StoredAction(
        action_id=uuid4(),
        owner_id="user_1",
        call_id="call_1",
        tool_name="create_support_ticket",
        arguments=CreateSupportTicketArgs(
            title="Login issue",
            description="I can't access my account.",
        ),
        status=status,
        created_at=1000,
        expires_at=1900,
    )


@pytest.fixture
def store(tmp_path: Path) -> SQLiteActionStore:
    action_store = SQLiteActionStore(
        tmp_path / "actions.db",
        clock=lambda: 1500,
    )
    action_store.initialize()
    return action_store


def test_action_persists_across_store_instances(tmp_path: Path) -> None:
    db_path = tmp_path / "actions.db"
    store = SQLiteActionStore(db_path)
    store.initialize()

    action = make_action()
    store.save(action)

    reopened_store = SQLiteActionStore(db_path)

    assert reopened_store.get(action.action_id) == action


def test_get_missing_action(store: SQLiteActionStore) -> None:
    with pytest.raises(ActionNotFoundError):
        store.get(uuid4())


def test_duplicate_action_does_not_overwrite_original(
    store: SQLiteActionStore,
) -> None:
    action = make_action()
    store.save(action)

    duplicate = action.model_copy(update={"owner_id": "user_2"})

    with pytest.raises(ActionStorageError):
        store.save(duplicate)

    assert store.get(action.action_id) == action


def test_cannot_register_executed_action(store: SQLiteActionStore) -> None:
    action = make_action(status="executed")

    with pytest.raises(ValueError):
        store.save(action)

    with pytest.raises(ActionNotFoundError):
        store.get(action.action_id)


def test_confirm_creates_ticket(store: SQLiteActionStore) -> None:
    action = make_action()
    store.save(action)

    ticket = store.confirm(action.action_id, action.owner_id)

    assert ticket.action_id == action.action_id
    assert ticket.title == action.arguments.title
    assert ticket.description == action.arguments.description
    assert ticket.created_at == 1500
    assert store.get(action.action_id).status == "executed"


def test_confirm_returns_existing_ticket_after_expiration(
    store: SQLiteActionStore,
    tmp_path: Path,
) -> None:
    action = make_action()
    store.save(action)

    original = store.confirm(action.action_id, action.owner_id)

    reopened_store = SQLiteActionStore(
        tmp_path / "actions.db",
        clock=lambda: 2500,
    )

    repeated = reopened_store.confirm(action.action_id, action.owner_id)

    assert repeated == original


def test_other_user_cannot_retrieve_executed_ticket(
    store: SQLiteActionStore,
) -> None:
    action = make_action()
    store.save(action)
    store.confirm(action.action_id, action.owner_id)

    with pytest.raises(ActionNotFoundError):
        store.confirm(action.action_id, "user_2")


def test_confirm_at_expiration_persists_expired_status(
    tmp_path: Path,
) -> None:
    action = make_action()

    store = SQLiteActionStore(
        tmp_path / "actions.db",
        clock=lambda: action.expires_at,
    )
    store.initialize()
    store.save(action)

    with pytest.raises(ActionExpiredError):
        store.confirm(action.action_id, action.owner_id)

    assert store.get(action.action_id).status == "expired"


def test_concurrent_confirmations_return_same_ticket(
    store: SQLiteActionStore,
) -> None:
    action = make_action()
    store.save(action)

    barrier = Barrier(2)

    def confirm() -> SupportTicket:
        barrier.wait(timeout=5)
        return store.confirm(action.action_id, action.owner_id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(confirm)
        second = executor.submit(confirm)

        first_ticket = first.result(timeout=10)
        second_ticket = second.result(timeout=10)

    assert first_ticket == second_ticket
    assert store.get(action.action_id).status == "executed"


def test_confirmation_rolls_back_ticket_on_status_update_failure(
    store: SQLiteActionStore,
    tmp_path: Path,
) -> None:
    action = make_action()
    store.save(action)

    db_path = tmp_path / "actions.db"

    with closing(sqlite3.connect(db_path, autocommit=True)) as conn:
        conn.execute(
            """
            CREATE TRIGGER fail_execution
            BEFORE UPDATE OF status ON actions
            WHEN NEW.status = 'executed'
            BEGIN
                SELECT RAISE(ABORT, 'Forced status update failure');
            END
            """
        )

        with pytest.raises(ActionStorageError) as exc_info:
            store.confirm(action.action_id, action.owner_id)

        assert isinstance(exc_info.value.__cause__, sqlite3.IntegrityError)
        assert "Forced status update failure" in str(exc_info.value.__cause__)

        ticket_count = conn.execute(
            "SELECT COUNT(*) FROM tickets WHERE action_id = ?",
            (str(action.action_id),),
        ).fetchone()[0]

    assert ticket_count == 0
    assert store.get(action.action_id).status == "pending"


def test_cancel_remains_idempotent_after_expiration(
    store: SQLiteActionStore,
    tmp_path: Path,
) -> None:
    action = make_action()
    store.save(action)

    cancelled = store.cancel(action.action_id, action.owner_id)

    assert cancelled.status == "cancelled"

    reopened_store = SQLiteActionStore(
        tmp_path / "actions.db",
        clock=lambda: 2500,
    )

    repeated = reopened_store.cancel(action.action_id, action.owner_id)

    assert repeated == cancelled


def test_other_user_cannot_cancel_action(
    store: SQLiteActionStore,
) -> None:
    action = make_action()
    store.save(action)

    with pytest.raises(ActionNotFoundError):
        store.cancel(action.action_id, "user_2")

    assert store.get(action.action_id).status == "pending"


def test_cannot_cancel_executed_action(
    store: SQLiteActionStore,
) -> None:
    action = make_action()
    store.save(action)

    ticket = store.confirm(action.action_id, action.owner_id)

    with pytest.raises(ActionConflictError):
        store.cancel(action.action_id, action.owner_id)

    assert store.confirm(action.action_id, action.owner_id) == ticket


def test_cancel_expired_action_persists_expired_status(
    tmp_path: Path,
) -> None:
    action = make_action()

    store = SQLiteActionStore(
        tmp_path / "actions.db",
        clock=lambda: action.expires_at,
    )
    store.initialize()
    store.save(action)

    with pytest.raises(ActionExpiredError):
        store.cancel(action.action_id, action.owner_id)

    assert store.get(action.action_id).status == "expired"


def test_concurrent_confirm_and_cancel_preserve_consistency(
    store: SQLiteActionStore,
    tmp_path: Path,
) -> None:
    action = make_action()
    store.save(action)

    barrier = Barrier(2)

    def confirm() -> SupportTicket:
        barrier.wait(timeout=5)
        return store.confirm(action.action_id, action.owner_id)

    def cancel() -> StoredAction:
        barrier.wait(timeout=5)
        return store.cancel(action.action_id, action.owner_id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        confirm_future = executor.submit(confirm)
        cancel_future = executor.submit(cancel)

        confirm_error = confirm_future.exception(timeout=10)
        cancel_error = cancel_future.exception(timeout=10)

    stored_action = store.get(action.action_id)

    with closing(sqlite3.connect(tmp_path / "actions.db", autocommit=True)) as conn:
        ticket_count = conn.execute(
            "SELECT COUNT(*) FROM tickets WHERE action_id = ?",
            (str(action.action_id),),
        ).fetchone()[0]

    if stored_action.status == "executed":
        assert confirm_error is None
        assert isinstance(cancel_error, ActionConflictError)
        assert ticket_count == 1
    else:
        assert stored_action.status == "cancelled"
        assert cancel_error is None
        assert isinstance(confirm_error, ActionConflictError)
        assert ticket_count == 0
