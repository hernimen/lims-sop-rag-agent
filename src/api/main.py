import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agent.runtime import build_lims_runtime
from api.routes import chat, health
from core.config import get_settings
from core.logging import configure_logging
from middleware.tracing import configure_langfuse, flush_langfuse

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    configure_langfuse(settings)
    logger.info("app.startup title=%s version=%s", settings.api_title, settings.api_version)

    database_url = settings.database_url
    conn_string = database_url[10:] if database_url.startswith("sqlite:///") else database_url

    async with AsyncSqliteSaver.from_conn_string(conn_string) as checkpointer:
        logger.info("checkpointer.initialized db=%s", database_url)

        runtime = build_lims_runtime(settings, checkpointer)
        app.state.agent_invoke = runtime.invoke

        logger.info("validation.middleware_enabled strict=%s", settings.block_uncertain_responses)

        yield

    if settings.langfuse_tracing:
        flush_langfuse(settings)

    logger.info("app.shutdown")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.api_title,
        version=settings.api_version,
        description="Agentic SOP and AI assistant for LIMS.",
        lifespan=lifespan,
    )
    app.include_router(chat.router)
    app.include_router(health.router)
    return app


app = create_app()


def run() -> None:
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    run()
