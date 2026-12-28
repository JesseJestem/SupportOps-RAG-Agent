from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status

from supportops.actions.exceptions import (
    ActionConflictError,
    ActionError,
    ActionExpiredError,
    ActionNotFoundError,
    ActionPermissionError,
    ActionStorageError,
)
from supportops.actions.models import ActionUser
from supportops.actions.service import ActionService
from supportops.api.agent_schemas import (
    ActionCancelledResponse,
    TicketCreatedResponse,
)
from supportops.api.auth import get_current_user
from supportops.api.dependencies import get_action_service


async def require_empty_body(request: Request) -> None:
    async for chunk in request.stream():
        if chunk:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Request body is not allowed",
            )


router = APIRouter(
    prefix="/actions",
    tags=["Actions"],
    dependencies=[Depends(require_empty_body)],
)


def _action_http_error(exc: ActionError) -> HTTPException:
    if isinstance(exc, ActionPermissionError):
        return HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Permission denied",
        )

    if isinstance(exc, ActionNotFoundError):
        return HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Action not found",
        )

    if isinstance(exc, ActionConflictError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Action conflicts with its current state",
        )

    if isinstance(exc, ActionExpiredError):
        return HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Action has expired",
        )

    if isinstance(exc, ActionStorageError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service temporarily unavailable",
        )

    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Action processing failed",
    )


@router.post("/{action_id}/confirm", response_model=TicketCreatedResponse)
def confirm_action(
    action_id: UUID,
    user: Annotated[ActionUser, Depends(get_current_user)],
    service: Annotated[ActionService, Depends(get_action_service)],
) -> TicketCreatedResponse:
    try:
        ticket = service.confirm(
            action_id=action_id,
            user=user,
        )

    except ActionError as exc:
        raise _action_http_error(exc) from exc

    return TicketCreatedResponse(
        kind="ticket_created",
        ticket_id=ticket.ticket_id,
        action_id=ticket.action_id,
        title=ticket.title,
        description=ticket.description,
        created_at=ticket.created_at,
    )


@router.post("/{action_id}/cancel", response_model=ActionCancelledResponse)
def cancel_action(
    action_id: UUID,
    user: Annotated[ActionUser, Depends(get_current_user)],
    service: Annotated[ActionService, Depends(get_action_service)],
) -> ActionCancelledResponse:
    try:
        action = service.cancel(
            action_id=action_id,
            user=user,
        )

    except ActionError as exc:
        raise _action_http_error(exc) from exc

    return ActionCancelledResponse(
        kind="action_cancelled",
        action_id=action.action_id,
    )
