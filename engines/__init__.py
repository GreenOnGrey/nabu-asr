"""The engines of the service: the catalog of each engine, the languages, the factory.

Heavy dependencies are imported lazily, inside the engine module: importing `engines` and the
contract tests cost no torch, no CTranslate2 and no weights (AGENTS.md).
"""

from __future__ import annotations

from config import Settings

from .base import Engine, EngineNotInstalled, Segment, StreamNotSupported, StreamSession, Transcript

# The interface languages of Nabu (FTR.NAB.MEM-0003 tech §2, nabu-asr.openapi.yaml). `auto` is not a
# language: it asks the engine to detect one, or to take its own.
AUTO_LANGUAGE = "auto"
LANGUAGES: dict[str, frozenset[str]] = {
    "whisper": frozenset({"ru", "en", "de", "es", "fr", "it", "zh"}),
    "gigaam": frozenset({"ru", "en"}),
}
# What GET /models reports: the models a deployment may choose for an engine. Whisper takes every
# name of faster-whisper (sizes, `.en` variants and distil models); GigaAM takes the checkpoints of
# the Russian line, v1-v4, single- and dual-head. The multilingual checkpoints of GigaAM speak more
# than ru and en, so they wait for a language list of their own (tech §2).
CATALOG: dict[str, tuple[str, ...]] = {
    "whisper": (
        "tiny",
        "tiny.en",
        "base",
        "base.en",
        "small",
        "small.en",
        "medium",
        "medium.en",
        "large-v1",
        "large-v2",
        "large-v3",
        "large-v3-turbo",
        "turbo",
        "distil-small.en",
        "distil-medium.en",
        "distil-large-v2",
        "distil-large-v3",
    ),
    "gigaam": (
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
    ),
}

__all__ = [
    "AUTO_LANGUAGE",
    "CATALOG",
    "LANGUAGES",
    "Engine",
    "EngineNotInstalled",
    "Segment",
    "StreamNotSupported",
    "StreamSession",
    "Transcript",
    "build_engine",
    "supported_languages",
]


def supported_languages(engine: str) -> frozenset[str]:
    """The languages of an engine; `auto` is accepted by every engine."""
    try:
        return LANGUAGES[engine]
    except KeyError as exc:
        raise ValueError(f"unknown engine {engine!r}") from exc


def build_engine(settings: Settings) -> Engine:
    """Load the engine of the deployment. Raises `EngineNotInstalled` when its extra is missing."""
    if settings.engine == "whisper":
        from .whisper import WhisperEngine

        return WhisperEngine(settings)
    if settings.engine == "gigaam":
        from .gigaam import GigaamEngine

        return GigaamEngine(settings)
    raise ValueError(f"unknown engine {settings.engine!r}")
