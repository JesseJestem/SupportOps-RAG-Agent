from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from supportops.tools.models import TicketDescription, TicketTitle

NonBlankText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
    ),
]


class _AgentSchema(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )


class AgentChatRequest(_AgentSchema):
    message: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=2000),
    ]


class AgentAnswerResponse(_AgentSchema):
    kind: Literal["answer"]
    answer: NonBlankText
    sources: list[NonBlankText] = Field(min_length=1)


class AgentAbstentionResponse(_AgentSchema):
    kind: Literal["abstention"]
    answer: NonBlankText
    sources: list[NonBlankText] = Field(max_length=0)


class PendingActionResponse(_AgentSchema):
    kind: Literal["pending_action"]
    action_id: UUID
    tool_name: Literal["create_support_ticket"]
    title: TicketTitle
    description: TicketDescription
    expires_at: int = Field(ge=0)


AgentChatResponse = Annotated[
    AgentAnswerResponse | AgentAbstentionResponse | PendingActionResponse,
    Field(discriminator="kind"),
]


class TicketCreatedResponse(_AgentSchema):
    kind: Literal["ticket_created"]
    ticket_id: UUID
    action_id: UUID
    title: TicketTitle
    description: TicketDescription
    created_at: int = Field(ge=0)


class ActionCancelledResponse(_AgentSchema):
    kind: Literal["action_cancelled"]
    action_id: UUID
