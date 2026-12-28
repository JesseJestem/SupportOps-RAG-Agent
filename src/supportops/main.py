from collections.abc import AsyncIterator, Callable
from contextlib import AbstractContextManager, asynccontextmanager

from fastapi import FastAPI

from supportops.api.chat import router as chat_router
from supportops.api.health import router as health_router
from supportops.bootstrap import build_chat_service
from supportops.config import AppConfig
from supportops.services.chat import ChatService

ServiceFactory = Callable[[AppConfig], AbstractContextManager[ChatService]]


def create_app(
    config: AppConfig | None = None,
    *,
    service_factory: ServiceFactory = build_chat_service,
) -> FastAPI:
    app_config = config if config is not None else AppConfig.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with service_factory(app_config) as service:
            app.state.chat_service = service

            try:
                yield
            finally:
                del app.state.chat_service

    app = FastAPI(
        title="SupportOps RAG Agent",
        lifespan=lifespan,
    )

    app.state.config = app_config

    app.include_router(health_router)
    app.include_router(chat_router)

    return app


app = create_app()
