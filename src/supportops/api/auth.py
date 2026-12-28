from secrets import compare_digest
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from supportops.actions.models import ActionUser
from supportops.api.dependencies import get_app_config
from supportops.config import AppConfig

bearer = HTTPBearer(auto_error=False)


def get_current_user(
    config: Annotated[AppConfig, Depends(get_app_config)],
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(bearer),
    ],
) -> ActionUser:
    if config.demo_token is None and config.readonly_token is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent authentication is unavailable",
        )

    if credentials is not None and credentials.credentials.isascii():
        token = credentials.credentials

        if config.demo_token is not None and compare_digest(
            token,
            config.demo_token.get_secret_value(),
        ):
            return ActionUser(
                user_id="demo_user",
                can_create_ticket=True,
            )

        if config.readonly_token is not None and compare_digest(
            token,
            config.readonly_token.get_secret_value(),
        ):
            return ActionUser(
                user_id="readonly_user",
                can_create_ticket=False,
            )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing authentication credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
