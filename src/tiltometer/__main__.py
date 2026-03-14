"""Entry point for ``python -m tiltometer``."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

import uvicorn

from tiltometer.api.app import create_app
from tiltometer.api.routes import SessionState
from tiltometer.config import TiltometerSettings, load_settings
from tiltometer.events import EventBus
from tiltometer.pipeline_manager import PipelineManager, PipelineState

logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Arguments to parse; defaults to sys.argv if None.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        prog="tiltometer",
        description="Real-time audio sentiment and influence analysis",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML config file (default: ./config.yaml)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="WAV file path; overrides audio source to file mode",
    )
    parser.add_argument(
        "--speaker-id",
        type=str,
        default="speaker_0",
        help="Speaker ID for file source (default: speaker_0)",
    )
    parser.add_argument(
        "--autostart",
        action="store_true",
        help="Automatically start the pipeline on launch",
    )
    return parser.parse_args(argv)


async def _async_main(
    settings: TiltometerSettings,
    args: argparse.Namespace,
) -> None:
    """Async application entry point.

    Args:
        settings: Application settings.
        args: Parsed CLI arguments.
    """
    # 1. Core — long-lived event bus and session state
    event_bus = EventBus()
    session_state = SessionState()

    # 2. Pipeline manager
    manager = PipelineManager(event_bus, settings, session_state)

    # CLI file override
    if args.file is not None:
        manager.set_file_override(str(args.file), speaker_id=args.speaker_id)

    # 3. FastAPI app with pipeline control
    app = create_app(
        settings,
        event_bus,
        session_state=session_state,
        pipeline_manager=manager,
    )

    # 4. Determine if we should autostart
    should_autostart = args.autostart or settings.autostart or args.file is not None

    # 5. Start server
    config = uvicorn.Config(
        app,
        host=settings.server_host,
        port=settings.server_port,
        log_level="debug" if args.debug else "info",
    )
    server = uvicorn.Server(config)

    if should_autostart:
        # Start pipeline then serve
        await manager.start()
        await server.serve()
    else:
        # Server only — pipeline started from dashboard
        await server.serve()

    # 6. Shutdown — stop pipeline if running
    if manager.state == PipelineState.RUNNING:
        await manager.stop()


def main(argv: list[str] | None = None) -> None:
    """Application entry point.

    Args:
        argv: Command-line arguments; defaults to sys.argv if None.
    """
    args = _parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    )

    settings = load_settings(config_path=args.config)
    logger.info("Tiltometer starting (source=%s)", settings.audio_source)

    asyncio.run(_async_main(settings, args))


if __name__ == "__main__":
    main()
