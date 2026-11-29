"""The engines of the service: the catalog of each engine, the languages, the factory.

Heavy dependencies are imported lazily, inside the engine module: importing `engines` and the
contract tests cost no torch, no CTranslate2 and no weights (AGENTS.md).
"""

from __future__ import annotations

from config import Settings

from .base import Engine, EngineNotInstalled, Segment, Transcript

# The interface languages of Nabu (FTR.NAB.MEM-0003 tech §2, nabu-asr.openapi.yaml). `auto` is not a
# language: it asks the engine to detect one, or to take its own.
AUTO_LANGUAGE = "auto"
LANGUAGES: dict[str, frozenset[str]] = {
    "whisper": frozenset({"ru", "en", "de", "es", "fr", "it", "zh"}),
    "gigaam": frozenset({"ru", "en"}),
}
# What GET /models reports: the models a deployment may choose for an engine.
CATALOG: dict[str, tuple[str, ...]] = {
    "whisper": ("tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"),
    "gigaam": ("v4_rnnt", "v4_ctc"),
}

__all__ = [
    "AUTO_LANGUAGE",
    "CATALOG",
    "LANGUAGES",
    "Engine",
    "EngineNotInstalled",
    "Segment",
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
