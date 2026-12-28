from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from supportops.actions.models import StoredAction
from supportops.answers.models import AnswerDecision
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


def to_agent_chat_response(
    result: AnswerDecision | StoredAction,
) -> AgentChatResponse:
    if isinstance(result, StoredAction):
        if result.status != "pending":
            raise ValueError("Only pending actions can be returned as confirmation previews")

        return PendingActionResponse(
            kind="pending_action",
            action_id=result.action_id,
            tool_name=result.tool_name,
            title=result.arguments.title,
            description=result.arguments.description,
            expires_at=result.expires_at,
        )

    if result.abstention_reason is not None:
        return AgentAbstentionResponse(
            kind="abstention",
            answer=result.answer,
            sources=result.sources,
        )

    return AgentAnswerResponse(
        kind="answer",
        answer=result.answer,
        sources=result.sources,
    )
