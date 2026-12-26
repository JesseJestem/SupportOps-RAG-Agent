from typing import Annotated, Literal, Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from supportops.tools.models import CreateSupportTicketArgs, TicketDescription, TicketTitle

UserID = Annotated[
    str,
    StringConstraints(
        strict=True,
        min_length=1,
        max_length=128,
        pattern=r"^\S+$",
    ),
]


CallID = Annotated[
    str,
    StringConstraints(
        strict=True,
        min_length=1,
        pattern=r"^\S+$",
    ),
]


ActionStatus = Literal[
    "pending",
    "executed",
    "cancelled",
    "expired",
]


class ActionUser(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    user_id: UserID
    can_create_ticket: bool = False


class PendingAction(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    kind: Literal["pending_action"] = "pending_action"
    action_id: UUID = Field(default_factory=uuid4)
    call_id: CallID
    tool_name: Literal["create_support_ticket"] = "create_support_ticket"
    status: Literal["pending"] = "pending"
    arguments: CreateSupportTicketArgs


class StoredAction(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    action_id: UUID
    owner_id: UserID
    call_id: CallID
    tool_name: Literal["create_support_ticket"]
    arguments: CreateSupportTicketArgs
    status: ActionStatus
    created_at: int = Field(ge=0)
    expires_at: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_expiration(self) -> Self:
        if self.expires_at <= self.created_at:
            raise ValueError("expires_at must be greater than created_at")

        return self


class SupportTicket(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    ticket_id: UUID
    action_id: UUID
    title: TicketTitle
    description: TicketDescription
    created_at: int = Field(ge=0)
