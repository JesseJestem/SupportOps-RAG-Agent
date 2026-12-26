import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from supportops.actions.clock import current_timestamp
from supportops.actions.exceptions import (
    ActionConflictError,
    ActionExpiredError,
    ActionNotFoundError,
    ActionStorageError,
)
from supportops.actions.models import StoredAction, SupportTicket, UserID
from supportops.tools.models import CreateSupportTicketArgs

_CREATE_ACTIONS = """
CREATE TABLE IF NOT EXISTS actions (
    action_id TEXT PRIMARY KEY NOT NULL,
    owner_id TEXT NOT NULL,
    call_id TEXT NOT NULL,
    tool_name TEXT NOT NULL CHECK (tool_name = 'create_support_ticket'),
    arguments_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'executed', 'cancelled', 'expired')),
    created_at INTEGER NOT NULL CHECK (created_at >= 0),
    expires_at INTEGER NOT NULL CHECK (expires_at > created_at)
)
"""


_CREATE_TICKETS = """
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY NOT NULL,
    action_id TEXT NOT NULL UNIQUE REFERENCES actions(action_id),
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    created_at INTEGER NOT NULL CHECK (created_at >= 0)
)
"""


class SQLiteActionStore:
    def __init__(
        self,
        db_path: Path,
        *,
        clock: Callable[[], int] = current_timestamp,
    ) -> None:
        self._db_path = db_path
        self._clock = clock

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            with closing(sqlite3.connect(self._db_path, autocommit=True)) as conn:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA foreign_keys = ON")
                conn.execute("BEGIN IMMEDIATE")

                try:
                    yield conn
                    conn.execute("COMMIT")
                finally:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")

        except sqlite3.Error as exc:
            raise ActionStorageError("Action storage operation failed") from exc

    def initialize(self) -> None:
        with self._transaction() as conn:
            conn.execute(_CREATE_ACTIONS)
            conn.execute(_CREATE_TICKETS)

    def save(self, action: StoredAction) -> None:
        if action.status != "pending":
            raise ValueError("Only pending actions can be saved")

        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO actions (
                    action_id,
                    owner_id,
                    call_id,
                    tool_name,
                    arguments_json,
                    status,
                    created_at,
                    expires_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(action.action_id),
                    action.owner_id,
                    action.call_id,
                    action.tool_name,
                    action.arguments.model_dump_json(),
                    action.status,
                    action.created_at,
                    action.expires_at,
                ),
            )

    @staticmethod
    def _row_to_action(row: sqlite3.Row) -> StoredAction:
        try:
            return StoredAction(
                action_id=UUID(row["action_id"]),
                owner_id=row["owner_id"],
                call_id=row["call_id"],
                tool_name=row["tool_name"],
                arguments=CreateSupportTicketArgs.model_validate_json(row["arguments_json"]),
                status=row["status"],
                created_at=row["created_at"],
                expires_at=row["expires_at"],
            )

        except ValueError as exc:
            raise ActionStorageError("Invalid stored action data") from exc

    def _get_action(
        self,
        conn: sqlite3.Connection,
        action_id: UUID,
    ) -> StoredAction:

        row = conn.execute(
            """
            SELECT
                action_id,
                owner_id,
                call_id,
                tool_name,
                arguments_json,
                status,
                created_at,
                expires_at
            FROM actions
            WHERE action_id = ?
            """,
            (str(action_id),),
        ).fetchone()

        if row is None:
            raise ActionNotFoundError("Action not found")

        return self._row_to_action(row)

    def get(self, action_id: UUID) -> StoredAction:
        with self._transaction() as conn:
            return self._get_action(conn, action_id)

    @staticmethod
    def _get_ticket(
        conn: sqlite3.Connection,
        action_id: UUID,
    ) -> SupportTicket:
        row = conn.execute(
            """
            SELECT
                ticket_id,
                action_id,
                title,
                description,
                created_at
            FROM tickets
            WHERE action_id = ?
            """,
            (str(action_id),),
        ).fetchone()

        if row is None:
            raise ActionStorageError("Executed action has no associated ticket")

        try:
            return SupportTicket(
                ticket_id=UUID(row["ticket_id"]),
                action_id=UUID(row["action_id"]),
                title=row["title"],
                description=row["description"],
                created_at=row["created_at"],
            )
        except ValueError as exc:
            raise ActionStorageError("Invalid stored ticket data") from exc

    @staticmethod
    def _insert_ticket(conn: sqlite3.Connection, action: StoredAction, now: int) -> SupportTicket:
        ticket = SupportTicket(
            ticket_id=uuid4(),
            action_id=action.action_id,
            title=action.arguments.title,
            description=action.arguments.description,
            created_at=now,
        )

        conn.execute(
            """
            INSERT INTO tickets (
                ticket_id,
                action_id,
                title,
                description,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(ticket.ticket_id),
                str(ticket.action_id),
                ticket.title,
                ticket.description,
                ticket.created_at,
            ),
        )

        return ticket

    @staticmethod
    def _update_status(
        conn: sqlite3.Connection,
        action_id: UUID,
        status: Literal["executed", "cancelled", "expired"],
    ) -> None:
        cursor = conn.execute(
            """
            UPDATE actions
            SET status = ?
            WHERE action_id = ? AND status = 'pending'
            """,
            (status, str(action_id)),
        )

        if cursor.rowcount != 1:
            raise ActionConflictError("Action is no longer pending")

    def confirm(
        self,
        action_id: UUID,
        owner_id: UserID,
    ) -> SupportTicket:
        with self._transaction() as conn:
            action = self._get_action(conn, action_id)

            if action.owner_id != owner_id:
                raise ActionNotFoundError("Action not found")

            if action.status == "executed":
                return self._get_ticket(conn, action_id)

            if action.status == "cancelled":
                raise ActionConflictError("Action has been cancelled")

            if action.status == "expired":
                raise ActionExpiredError("Action has expired")

            now = self._clock()

            if now >= action.expires_at:
                self._update_status(conn, action_id, "expired")

            else:
                ticket = self._insert_ticket(conn, action, now)
                self._update_status(conn, action_id, "executed")
                return ticket

        raise ActionExpiredError("Action has expired")

    def cancel(
        self,
        action_id: UUID,
        owner_id: UserID,
    ) -> StoredAction:
        with self._transaction() as conn:
            action = self._get_action(conn, action_id)

            if action.owner_id != owner_id:
                raise ActionNotFoundError("Action not found")

            if action.status == "cancelled":
                return action

            if action.status == "executed":
                raise ActionConflictError("Action has already been executed")

            if action.status == "expired":
                raise ActionExpiredError("Action has expired")

            now = self._clock()

            if now >= action.expires_at:
                self._update_status(conn, action_id, "expired")

            else:
                self._update_status(conn, action_id, "cancelled")
                return self._get_action(conn, action_id)

        raise ActionExpiredError("Action has expired")
