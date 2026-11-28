"""A fake engine for the contract tests: no weights, no torch, no CTranslate2 (AGENTS.md)."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from engines.base import Engine, Segment, Transcript


@dataclass(frozen=True, slots=True)
class Call:
    language: str | None
    vad_filter: bool
    bytes: int


class FakeEngine(Engine):
    """Answers a fixed transcript; records how the contract called it."""

    name = "fake"
    languages = frozenset({"ru", "en"})
    default_language = "ru"

    def __init__(self, model: str = "fake-1") -> None:
        super().__init__(model)
        self.calls: list[Call] = []
        self.text = "проверка распознавания речи"
        self.detected_language = "ru"
        self.failure: Exception | None = None

    def transcribe(self, audio: Path, *, language: str | None, vad_filter: bool) -> Transcript:
        self.calls.append(
            Call(language=language, vad_filter=vad_filter, bytes=audio.stat().st_size)
        )
        if self.failure is not None:
            raise self.failure
        resolved = language or self.detected_language
        return Transcript(
            text=self.text,
            segments=(Segment(start=0.0, end=1.4, text=self.text),),
            language=resolved,
            engine=self.name,
            model=self.model,
        )


def copy_decoder(source: Path, target: Path) -> None:
    """Stands in for ffmpeg in the contract tests; ffmpeg itself is covered by the image smoke."""
    shutil.copyfile(source, target)
