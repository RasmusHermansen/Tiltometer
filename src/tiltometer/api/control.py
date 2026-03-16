"""Pipeline control REST endpoints."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException

from tiltometer.api.schemas import (
    DeviceInfo,
    ModelsInfo,
    PipelineConfigResponse,
    PipelineConfigUpdate,
    PipelineStateResponse,
)
from tiltometer.pipeline_manager import PipelineState

if TYPE_CHECKING:
    from tiltometer.pipeline_manager import PipelineManager

logger = logging.getLogger(__name__)


def create_control_router(manager: PipelineManager) -> APIRouter:
    """Create the pipeline control API router.

    Args:
        manager: Pipeline lifecycle manager.

    Returns:
        Configured APIRouter with control endpoints.
    """
    router = APIRouter(prefix="/api")
    _active_operation: asyncio.Task[None] | None = None

    @router.get("/devices", response_model=list[DeviceInfo])
    async def list_devices() -> list[DeviceInfo]:
        """List available audio input devices."""
        loop = asyncio.get_running_loop()
        try:
            devices = await loop.run_in_executor(None, _query_devices)
        except Exception as exc:
            logger.warning("Failed to query audio devices: %s", exc)
            return []
        return devices

    @router.get("/models", response_model=ModelsInfo)
    async def list_models() -> ModelsInfo:
        """List available model options for pipeline configuration."""
        whisper_devices = ["cpu"]
        try:
            import torch

            if torch.cuda.is_available():
                whisper_devices.append("cuda")
        except ImportError:
            pass
        return ModelsInfo(
            whisper_models=[
                "tiny",
                "base",
                "small",
                "medium",
                "large-v2",
                "large-v3",
                "large-v3-turbo",
            ],
            whisper_devices=whisper_devices,
            whisper_compute_types=["float16", "float32", "int8", "int8_float16"],
            sentiment_models=[
                "SamLowe/roberta-base-go_emotions",
            ],
            ser_models=[
                "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
            ],
            audio_sources=["microphone", "discord"],
        )

    @router.get("/pipeline/state", response_model=PipelineStateResponse)
    async def get_pipeline_state() -> PipelineStateResponse:
        """Get current pipeline state."""
        return PipelineStateResponse(
            state=manager.state.value,
            error=manager.error,
            detail=manager.detail,
        )

    @router.get("/pipeline/config", response_model=PipelineConfigResponse)
    async def get_pipeline_config() -> PipelineConfigResponse:
        """Get current pipeline configuration."""
        config = manager.get_config()
        return PipelineConfigResponse(**config)

    @router.put("/pipeline/config", response_model=PipelineConfigResponse)
    async def update_pipeline_config(
        update: PipelineConfigUpdate,
    ) -> PipelineConfigResponse:
        """Update pipeline configuration. Only when pipeline is idle."""
        if manager.state not in (PipelineState.IDLE, PipelineState.ERROR):
            raise HTTPException(
                status_code=409,
                detail=f"Cannot update config in state {manager.state.value}",
            )
        updates = update.model_dump(exclude_none=True)
        if updates:
            manager.update_settings(updates)
        config = manager.get_config()
        return PipelineConfigResponse(**config)

    @router.post("/pipeline/start", response_model=PipelineStateResponse)
    async def start_pipeline() -> PipelineStateResponse:
        """Start the pipeline. Only when idle."""
        nonlocal _active_operation
        if manager.state not in (PipelineState.IDLE, PipelineState.ERROR):
            raise HTTPException(
                status_code=409,
                detail=f"Cannot start pipeline in state {manager.state.value}",
            )
        if _active_operation is not None and not _active_operation.done():
            raise HTTPException(
                status_code=409,
                detail="Pipeline operation already in progress",
            )
        # Start as background task so response returns immediately
        _active_operation = asyncio.create_task(_start_pipeline(manager))
        return PipelineStateResponse(state="starting", detail="Pipeline starting...")

    @router.post("/pipeline/stop", response_model=PipelineStateResponse)
    async def stop_pipeline() -> PipelineStateResponse:
        """Stop the pipeline. Only when running."""
        nonlocal _active_operation
        if manager.state != PipelineState.RUNNING:
            raise HTTPException(
                status_code=409,
                detail=f"Cannot stop pipeline in state {manager.state.value}",
            )
        if _active_operation is not None and not _active_operation.done():
            raise HTTPException(
                status_code=409,
                detail="Pipeline operation already in progress",
            )
        _active_operation = asyncio.create_task(_stop_pipeline(manager))
        return PipelineStateResponse(state="stopping", detail="Pipeline stopping...")

    return router


async def _start_pipeline(manager: PipelineManager) -> None:
    """Background task to start the pipeline with error handling."""
    try:
        await manager.start()
    except Exception:
        logger.exception("Background pipeline start failed")


async def _stop_pipeline(manager: PipelineManager) -> None:
    """Background task to stop the pipeline with error handling."""
    try:
        await manager.stop()
    except Exception:
        logger.exception("Background pipeline stop failed")


def _query_devices() -> list[DeviceInfo]:
    """Query audio input devices via sounddevice. Runs in executor."""
    import sounddevice as sd

    devices = sd.query_devices()
    default_input = sd.default.device[0]
    result: list[DeviceInfo] = []
    for i, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            result.append(
                DeviceInfo(
                    index=i,
                    name=dev["name"],
                    max_input_channels=dev["max_input_channels"],
                    default_samplerate=dev["default_samplerate"],
                    is_default=(i == default_input),
                )
            )
    return result
