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

logger = logging.getLogger(__name__)

DASHBOARD_DIR = Path(__file__).resolve().parent.parent.parent.parent / "dashboard"


def create_app(
    settings: TiltometerSettings,
    event_bus: EventBus,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        settings: Application settings.
        event_bus: Event bus for pub/sub communication.

    Returns:
        Configured FastAPI application.
    """
    ws_manager = ConnectionManager(event_bus)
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
    router = create_router(event_bus, session_state)
    app.include_router(router)

    # WebSocket endpoint
    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        """WebSocket endpoint for real-time event streaming."""
        await ws_manager.connect(websocket)
        try:
            while True:
                await websocket.receive_text()  # keep alive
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
