"""Tests for configuration loading."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from tiltometer.config import TiltometerSettings, load_settings


def test_default_settings() -> None:
    settings = TiltometerSettings()
    assert settings.audio_source == "discord"
    assert settings.whisper_model_size == "large-v3-turbo"
    assert settings.whisper_device == "cuda"
    assert settings.sentiment_device == "cpu"
    assert settings.server_port == 8000
    assert settings.persistence_enabled is False
    assert settings.vad_min_silence_ms == 300
    assert settings.vad_max_speech_s == 15.0
    assert settings.vad_min_segment_s == 0.3
    assert settings.influence_ema_alpha == 0.3
    assert settings.influence_window_s == 60.0


def test_settings_from_kwargs() -> None:
    settings = TiltometerSettings(
        audio_source="microphone",
        server_port=9000,
        persistence_enabled=True,
    )
    assert settings.audio_source == "microphone"
    assert settings.server_port == 9000
    assert settings.persistence_enabled is True


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TILTOMETER_AUDIO_SOURCE", "microphone")
    monkeypatch.setenv("TILTOMETER_SERVER_PORT", "3000")
    monkeypatch.setenv("TILTOMETER_PERSISTENCE_ENABLED", "true")

    settings = TiltometerSettings()
    assert settings.audio_source == "microphone"
    assert settings.server_port == 3000
    assert settings.persistence_enabled is True


def test_load_settings_from_yaml(tmp_path: Path) -> None:
    config: dict[str, Any] = {
        "audio_source": "microphone",
        "server_port": 4000,
        "whisper_model_size": "small",
    }
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(yaml.dump(config))

    settings = load_settings(config_path=yaml_path)
    assert settings.audio_source == "microphone"
    assert settings.server_port == 4000
    assert settings.whisper_model_size == "small"


def test_load_settings_missing_file_uses_defaults() -> None:
    settings = load_settings(config_path=Path("/nonexistent/config.yaml"))
    assert settings.audio_source == "discord"
    assert settings.server_port == 8000


def test_env_overrides_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config: dict[str, Any] = {"server_port": 4000}
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(yaml.dump(config))

    monkeypatch.setenv("TILTOMETER_SERVER_PORT", "5000")

    settings = load_settings(config_path=yaml_path)
    assert settings.server_port == 5000
