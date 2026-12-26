from collections.abc import Callable
from uuid import UUID

from supportops.actions.clock import current_timestamp
from supportops.actions.exceptions import ActionPermissionError
from supportops.actions.models import (
    ActionUser,
    PendingAction,
    StoredAction,
    SupportTicket,
)
from supportops.actions.store import SQLiteActionStore


class ActionService:
    def __init__(
        self,
        store: SQLiteActionStore,
        *,
        ttl_seconds: int = 900,
        clock: Callable[[], int] = current_timestamp,
    ) -> None:
        if not isinstance(ttl_seconds, int) or isinstance(ttl_seconds, bool):
            raise TypeError("ttl_seconds must be an integer")

        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be a positive integer")

        self._store = store
        self._ttl_seconds = ttl_seconds
        self._clock = clock

    @staticmethod
    def _require_ticket_permission(user: ActionUser) -> None:
        if not user.can_create_ticket:
            raise ActionPermissionError("Ticket creation is not permitted")

    def register(
        self,
        pending: PendingAction,
        user: ActionUser,
    ) -> StoredAction:
        self._require_ticket_permission(user)

        now = self._clock()

        action = StoredAction(
            action_id=pending.action_id,
            owner_id=user.user_id,
            call_id=pending.call_id,
            tool_name=pending.tool_name,
            arguments=pending.arguments,
            status="pending",
            created_at=now,
            expires_at=now + self._ttl_seconds,
        )

        self._store.save(action)

        return action

    def confirm(
        self,
        action_id: UUID,
        user: ActionUser,
    ) -> SupportTicket:
        self._require_ticket_permission(user)

        return self._store.confirm(
            action_id=action_id,
            owner_id=user.user_id,
        )

    def cancel(
        self,
        action_id: UUID,
        user: ActionUser,
    ) -> StoredAction:
        return self._store.cancel(
            action_id=action_id,
            owner_id=user.user_id,
        )
