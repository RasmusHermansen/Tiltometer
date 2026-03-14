"""Entry point for ``python -m tiltometer``."""

import argparse
import logging
from pathlib import Path

from tiltometer.config import load_settings


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Application entry point."""
    args = _parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    )

    settings = load_settings(config_path=args.config)
    logger = logging.getLogger(__name__)
    logger.info("Tiltometer starting (source=%s)", settings.audio_source)

    # TODO(foundation): Wire pipeline components once implemented
    # 1. Initialize EventBus
    # 2. Load ML models
    # 3. Wire event subscribers
    # 4. Start audio pipeline
    # 5. Start FastAPI server via uvicorn

    logger.info("Pipeline not yet wired — exiting. See plan/backlog.md.")


if __name__ == "__main__":
    main()
