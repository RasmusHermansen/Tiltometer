"""Pydantic Settings configuration with YAML + environment variable loading."""

import logging
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource

logger = logging.getLogger(__name__)


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML config file, returning an empty dict if missing."""
    if not path.is_file():
        return {}
    with open(path) as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


# Module-level storage for the YAML path, set before constructing settings.
_yaml_config_path: Path | None = None


class YamlSettingsSource(PydanticBaseSettingsSource):
    """Custom settings source that reads from a YAML file.

    Caches the YAML data on first access to avoid re-reading the file
    for every field during settings construction.
    """

    def __init__(self, settings_cls: type[BaseSettings]) -> None:
        super().__init__(settings_cls)
        self._yaml_data: dict[str, Any] | None = None

    def _get_yaml_data(self) -> dict[str, Any]:
        if self._yaml_data is None:
            self._yaml_data = _load_yaml(_yaml_config_path or Path("config.yaml"))
        return self._yaml_data

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        yaml_data = self._get_yaml_data()
        val = yaml_data.get(field_name)
        return val, field_name, val is not None

    def __call__(self) -> dict[str, Any]:
        return self._get_yaml_data()


class TiltometerSettings(BaseSettings):
    """Application settings. Loaded from YAML, overridden by env vars.

    Priority (highest to lowest):
    1. Constructor kwargs (init)
    2. Environment variables (TILTOMETER_ prefix)
    3. YAML config file
    4. Field defaults
    """

    model_config = {"env_prefix": "TILTOMETER_"}

    # --- Audio source ---
    audio_source: str = Field(
        default="discord",
        description="Audio source type: 'discord' or 'microphone'",
    )
    discord_token: str = Field(default="", description="Discord bot token")
    microphone_device: int | None = Field(
        default=None,
        description="Microphone device index (None = system default)",
    )

    # --- Transcription ---
    whisper_model_size: str = Field(
        default="large-v3-turbo",
        description="faster-whisper model size",
    )
    whisper_device: str = Field(
        default="cuda",
        description="Device for Whisper inference: 'cuda' or 'cpu'",
    )
    whisper_compute_type: str = Field(
        default="float16",
        description="CTranslate2 compute type",
    )
    whisper_language: str | None = Field(
        default=None,
        description="ISO 639-1 language code (e.g. 'da'). None = auto-detect",
    )
    whisper_beam_size: int = Field(
        default=5,
        description="Beam search width (1=greedy, 5=accurate)",
    )
    whisper_initial_prompt: str | None = Field(
        default=None,
        description="Context prompt to prime the decoder",
    )
    whisper_condition_on_previous_text: bool = Field(
        default=True,
        description="Use prior segment text as context",
    )
    whisper_word_timestamps: bool = Field(
        default=True,
        description="Enable word-level timing",
    )
    whisper_repetition_penalty: float = Field(
        default=1.2,
        description="Penalize repeated tokens",
    )

    # --- Sentiment ---
    sentiment_model_name: str = Field(
        default="SamLowe/roberta-base-go_emotions",
        description="HuggingFace sentiment model ID",
    )
    sentiment_device: str = Field(
        default="cpu",
        description="Device for sentiment inference: 'cuda' or 'cpu'",
    )

    # --- Speech Emotion Recognition (SER) ---
    ser_enabled: bool = Field(
        default=False,
        description="Enable wav2vec2-based speech emotion recognition",
    )
    ser_model_name: str = Field(
        default="ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
        description="HuggingFace SER model ID",
    )
    ser_device: str = Field(
        default="cpu",
        description="Device for SER inference: 'cuda' or 'cpu'",
    )
    ser_fusion_alpha: float = Field(
        default=0.6,
        description="Fusion weight: 0.0=audio-only, 1.0=text-only",
    )

    # --- VAD ---
    vad_min_silence_ms: int = Field(
        default=300,
        description="Silence duration (ms) to trigger speech end",
    )
    vad_max_speech_s: float = Field(
        default=15.0,
        description="Max speech duration (s) before force-emit",
    )
    vad_min_segment_s: float = Field(
        default=0.3,
        description="Minimum segment length (s) to keep",
    )

    # --- API ---
    server_host: str = Field(default="0.0.0.0", description="API server host")
    server_port: int = Field(default=8000, description="API server port")

    # --- Persistence ---
    persistence_enabled: bool = Field(
        default=False,
        description="Enable PostgreSQL persistence",
    )
    database_url: str = Field(
        default="",
        description="PostgreSQL connection string",
    )

    # --- Pipeline ---
    autostart: bool = Field(
        default=False,
        description="Automatically start pipeline on launch",
    )

    # --- Influence ---
    influence_ema_alpha: float = Field(
        default=0.3,
        description="EMA smoothing factor for influence tracking",
    )
    influence_window_s: float = Field(
        default=60.0,
        description="Sliding window (s) for influence history",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Priority: init > env > yaml > defaults."""
        return (
            init_settings,
            env_settings,
            YamlSettingsSource(settings_cls),
        )


def load_settings(config_path: Path | None = None) -> TiltometerSettings:
    """Load settings from YAML file + environment variable overrides.

    Args:
        config_path: Explicit path to YAML config. If None, uses
            TILTOMETER_CONFIG env var or falls back to ./config.yaml.
    """
    global _yaml_config_path

    if config_path is None:
        env_path = os.environ.get("TILTOMETER_CONFIG")
        config_path = Path(env_path) if env_path else Path("config.yaml")

    _yaml_config_path = config_path
    yaml_data = _load_yaml(config_path)
    if yaml_data:
        logger.info("Loaded config from %s", config_path)

    return TiltometerSettings()
