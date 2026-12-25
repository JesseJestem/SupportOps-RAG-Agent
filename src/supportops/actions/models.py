from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from supportops.tools.models import CreateSupportTicketArgs


class PendingAction(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    kind: Literal["pending_action"] = "pending_action"
    action_id: UUID = Field(default_factory=uuid4)
    call_id: Annotated[
        str,
        StringConstraints(
            min_length=1,
            pattern=r"^\S+$",
        ),
    ]
    tool_name: Literal["create_support_ticket"] = "create_support_ticket"
    status: Literal["pending"] = "pending"
    arguments: CreateSupportTicketArgs
