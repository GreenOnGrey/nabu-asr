"""A fake engine for the contract tests: no weights, no torch, no CTranslate2 (AGENTS.md)."""

from __future__ import annotations

import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

from engines.base import Engine, Segment, StreamSession, Transcript


@dataclass(frozen=True, slots=True)
class Call:
    language: str | None
    vad_filter: bool
    bytes: int


class FakeStream(StreamSession):
    """One dictation of the fake engine: a word per enough samples, the whole text at the end."""

    def __init__(self) -> None:
        self.frames = 0
        self.samples = 0
        self.finished = False
        self.closed = False

    def feed(self, pcm: bytes) -> str:
        self.frames += 1
        self.samples += len(pcm) // 2
        if self.samples < 1600:
            return ""
        words = ["проверка", "диктовки"]
        return " ".join(words[: min(self.frames, len(words))])

    def finish(self) -> str:
        self.finished = True
        return "проверка диктовки"

    def close(self) -> None:
        self.closed = True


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
        # A test holds a recognition in the model to see the state it has meanwhile.
        self.gate: threading.Event | None = None
        self.stream = FakeStream()
        self.streams: list[tuple[str | None, int, int]] = []

    def open_stream(self, language: str | None, context_ms: int, step_ms: int = 0) -> StreamSession:
        self.streams.append((language, context_ms, step_ms))
        return self.stream

    def transcribe(self, audio: Path, *, language: str | None, vad_filter: bool) -> Transcript:
        self.calls.append(
            Call(language=language, vad_filter=vad_filter, bytes=audio.stat().st_size)
        )
        if self.gate is not None:
            self.gate.wait(10)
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
