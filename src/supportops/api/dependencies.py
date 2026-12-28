from typing import cast

from fastapi import Request

from supportops.config import AppConfig
from supportops.services.chat import ChatService


def get_chat_service(request: Request) -> ChatService:
    return cast(ChatService, request.app.state.chat_service)


def get_app_config(request: Request) -> AppConfig:
    return cast(AppConfig, request.app.state.config)
