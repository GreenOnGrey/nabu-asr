"""ASR_ENGINE, ASR_MODEL, ASR_MODEL_REVISION, ASR_TIMEOUT, ASR_MODEL_PATH (tech §7)."""

from __future__ import annotations

import pytest

from config import Settings, parse_duration
from engines import CATALOG, build_engine, supported_languages


@pytest.mark.parametrize(
    ("value", "seconds"),
    [("7200", 7200.0), ("2h", 7200.0), ("90m", 5400.0), ("1h30m", 5400.0), ("30s", 30.0)],
)
def test_parse_duration(value: str, seconds: float) -> None:
    assert parse_duration(value) == seconds


@pytest.mark.parametrize("value", ["", "0", "-1", "2h!", "h"])
def test_parse_duration_rejects_garbage(value: str) -> None:
    with pytest.raises(ValueError):
        parse_duration(value)


def test_defaults_are_the_live_lane_of_the_stand() -> None:
    settings = Settings.from_env({})

    assert (settings.engine, settings.model) == ("whisper", "small")
    assert settings.revision is None
    assert str(settings.model_path) == "/models"
    assert settings.timeout == 7200.0


def test_gigaam_has_its_own_default_model() -> None:
    settings = Settings.from_env({"ASR_ENGINE": "gigaam"})

    assert settings.model == "v4_rnnt"


def test_every_engine_variable_is_read() -> None:
    settings = Settings.from_env(
        {
            "ASR_ENGINE": "gigaam",
            "ASR_MODEL": "v4_ctc",
            "ASR_MODEL_REVISION": "abc123",
            "ASR_MODEL_PATH": "/cache",
            "ASR_TIMEOUT": "20m",
        }
    )

    assert settings.engine == "gigaam"
    assert settings.model == "v4_ctc"
    assert settings.revision == "abc123"
    assert str(settings.model_path) == "/cache"
    assert settings.timeout == 1200.0


def test_unknown_engine_is_a_configuration_error() -> None:
    with pytest.raises(ValueError, match="ASR_ENGINE"):
        Settings.from_env({"ASR_ENGINE": "vosk"})


def test_build_engine_rejects_an_unknown_engine() -> None:
    settings = Settings(
        engine="vosk",
        model="small",
        revision=None,
        model_path="/models",
        timeout=7200.0,
        lane="live",
    )
    with pytest.raises(ValueError, match="vosk"):
        build_engine(settings)


def test_languages_of_the_engines() -> None:
    assert supported_languages("whisper") == {"ru", "en", "de", "es", "fr", "it", "zh"}
    assert supported_languages("gigaam") == {"ru", "en"}
    with pytest.raises(ValueError):
        supported_languages("vosk")


def test_catalog_has_the_models_of_the_spec() -> None:
    whisper = CATALOG["whisper"]
    assert {
        "tiny",
        "base",
        "small",
        "medium",
        "large-v1",
        "large-v2",
        "large-v3",
        "large-v3-turbo",
        "turbo",
    } <= set(whisper)
    assert {"small.en", "distil-large-v3"} <= set(whisper)
    assert CATALOG["gigaam"] == (
        "v1_ctc",
        "v1_rnnt",
        "v2_ctc",
        "v2_rnnt",
        "v3_ctc",
        "v3_rnnt",
        "v3_e2e_ctc",
        "v3_e2e_rnnt",
        "v4_ctc",
        "v4_rnnt",
    )
