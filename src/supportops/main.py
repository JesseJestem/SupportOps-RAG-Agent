from collections.abc import AsyncIterator, Callable
from contextlib import AbstractContextManager, asynccontextmanager

from fastapi import FastAPI

from supportops.api.actions import router as actions_router
from supportops.api.agent_chat import router as agent_chat_router
from supportops.api.chat import router as chat_router
from supportops.api.health import router as health_router
from supportops.bootstrap import AppServices, build_services
from supportops.config import AppConfig
from supportops.services.chat import ChatService

ServiceFactory = Callable[
    [AppConfig],
    AbstractContextManager[AppServices | ChatService],
]


def create_app(
    config: AppConfig | None = None,
    *,
    service_factory: ServiceFactory = build_services,
) -> FastAPI:
    app_config = config if config is not None else AppConfig.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with service_factory(app_config) as result:
            if isinstance(result, AppServices):
                services = result
            else:
                services = AppServices(
                    chat=result,
                    agent_chat=None,
                    actions=None,
                )

            app.state.chat_service = services.chat
            app.state.agent_chat_service = services.agent_chat
            app.state.action_service = services.actions

            try:
                yield
            finally:
                del app.state.chat_service
                del app.state.agent_chat_service
                del app.state.action_service

    app = FastAPI(
        title="SupportOps RAG Agent",
        lifespan=lifespan,
    )

    app.state.config = app_config

    app.include_router(health_router)
    app.include_router(chat_router)
    app.include_router(agent_chat_router)
    app.include_router(actions_router)

    return app


app = create_app()
