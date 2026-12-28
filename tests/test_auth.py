from collections.abc import Iterator
from typing import Annotated

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from supportops.actions.models import ActionUser
from supportops.api.auth import get_current_user
from supportops.config import AppConfig


def make_auth_app(config: AppConfig) -> FastAPI:
    app = FastAPI()
    app.state.config = config

    @app.get("/me")
    def current_user(
        user: Annotated[ActionUser, Depends(get_current_user)],
    ) -> ActionUser:
        return user

    return app


@pytest.fixture
def client() -> Iterator[TestClient]:
    config = AppConfig(
        demo_token=SecretStr("test-demo-token"),
        readonly_token=SecretStr("test-readonly-token"),
    )

    with TestClient(make_auth_app(config)) as test_client:
        yield test_client


@pytest.mark.parametrize(
    "token,user_id,can_create_ticket",
    [
        ("test-demo-token", "demo_user", True),
        ("test-readonly-token", "readonly_user", False),
    ],
)
def test_valid_token_resolves_user(
    client: TestClient,
    token: str,
    user_id: str,
    can_create_ticket: bool,
) -> None:
    response = client.get(
        "/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "user_id": user_id,
        "can_create_ticket": can_create_ticket,
    }


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer unknown-token"},
    ],
    ids=["missing-token", "invalid-token"],
)
def test_invalid_credentials_are_rejected(
    client: TestClient,
    headers: dict[str, str],
) -> None:
    response = client.get("/me", headers=headers)

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_authentication_without_configured_tokens_returns_503() -> None:
    app = make_auth_app(AppConfig())

    with TestClient(app) as client:
        response = client.get(
            "/me",
            headers={"Authorization": "Bearer unknown-token"},
        )

    assert response.status_code == 503
