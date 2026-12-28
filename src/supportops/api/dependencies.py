from typing import cast

from fastapi import HTTPException, Request, status

from supportops.actions.service import ActionService
from supportops.config import AppConfig
from supportops.services.agent_chat import AgentChatService
from supportops.services.chat import ChatService


def get_chat_service(request: Request) -> ChatService:
    return cast(ChatService, request.app.state.chat_service)


def get_app_config(request: Request) -> AppConfig:
    return cast(AppConfig, request.app.state.config)


def get_agent_chat_service(request: Request) -> AgentChatService:
    service = cast(
        AgentChatService | None,
        request.app.state.agent_chat_service,
    )

    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent service is unavailable",
        )

    return service


def get_action_service(request: Request) -> ActionService:
    service = cast(
        ActionService | None,
        request.app.state.action_service,
    )

    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Action service is unavailable",
        )

    return service
