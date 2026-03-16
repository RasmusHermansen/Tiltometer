"""FastAPI application factory."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from tiltometer.api.routes import SessionState, create_router
from tiltometer.api.websocket import ConnectionManager

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from tiltometer.config import TiltometerSettings
    from tiltometer.events import EventBus
    from tiltometer.influence.engine import InfluenceEngine
    from tiltometer.persistence.protocol import SessionRepository
    from tiltometer.pipeline_manager import PipelineManager

logger = logging.getLogger(__name__)

DASHBOARD_DIR = Path(__file__).resolve().parent.parent.parent.parent / "dashboard"


def create_app(
    settings: TiltometerSettings,
    event_bus: EventBus,
    repo: SessionRepository | None = None,
    session_state: SessionState | None = None,
    influence_engine: InfluenceEngine | None = None,
    pipeline_manager: PipelineManager | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        settings: Application settings.
        event_bus: Event bus for pub/sub communication.
        repo: Optional session repository for historical queries.
        session_state: Optional external session state; creates new if None.
        influence_engine: Optional influence engine for session reset.
        pipeline_manager: Optional pipeline manager for control endpoints.

    Returns:
        Configured FastAPI application.
    """
    ws_manager = ConnectionManager(event_bus)
    if session_state is None:
        session_state = SessionState()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Application lifespan: startup and shutdown."""
        ws_manager.subscribe()
        logger.info("API started on %s:%d", settings.server_host, settings.server_port)
        yield
        ws_manager.unsubscribe()
        logger.info("API shutdown")

    app = FastAPI(
        title="Tiltometer",
        description="Real-time audio sentiment and influence analysis",
        version="0.1.0",
        lifespan=lifespan,
    )

    # REST routes
    router = create_router(
        event_bus,
        session_state,
        repo,
        influence_engine=influence_engine,
        audio_source_name=settings.audio_source,
        pipeline_manager=pipeline_manager,
    )
    app.include_router(router)

    # Pipeline control routes
    if pipeline_manager is not None:
        from tiltometer.api.control import create_control_router

        control_router = create_control_router(pipeline_manager)
        app.include_router(control_router)

    # WebSocket endpoint
    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        """WebSocket endpoint for real-time event streaming."""
        await ws_manager.connect(websocket)
        try:
            while True:
                # Keep alive — silently ignore client pings
                await websocket.receive_text()
        except WebSocketDisconnect:
            await ws_manager.disconnect(websocket)

    # Static files (dashboard)
    if DASHBOARD_DIR.is_dir():
        app.mount(
            "/",
            StaticFiles(directory=str(DASHBOARD_DIR), html=True),
            name="dashboard",
        )

    return app
