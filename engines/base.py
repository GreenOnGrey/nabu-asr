"""The one interface of an engine: the contract knows neither Whisper nor GigaAM (AGENTS.md).

An engine answers a transcript with segments and timestamps; the engine and the model are reported
as data. Nothing here stores, returns or logs the audio.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar


@dataclass(frozen=True, slots=True)
class Segment:
    """A piece of the recording with its place in it, in seconds."""

    start: float
    end: float
    text: str


@dataclass(frozen=True, slots=True)
class Transcript:
    """The engine-neutral answer of POST /asr (FTR.NAB.MEM-0003 tech §2)."""

    text: str
    segments: tuple[Segment, ...]
    language: str
    engine: str
    model: str


class EngineNotInstalled(RuntimeError):
    """The engine extra is missing from the image. The message names the extra and nothing else."""


class StreamNotSupported(RuntimeError):
    """The engine has no streaming mode: live dictation needs one (FTR.NAB.CHAT-0007 R3)."""


class StreamSession(ABC):
    """One dictation: 16 kHz mono s16le PCM in, the text so far out.

    The session keeps its state between frames, so the text of a frame is the whole utterance, not
    a piece of it: the caller replaces what it shows instead of appending.
    """

    @abstractmethod
    def feed(self, pcm: bytes) -> str:
        """Take a piece of the utterance; answer the text so far."""

    @abstractmethod
    def finish(self) -> str:
        """Finish the utterance; answer the text so far."""

    def close(self) -> None:
        """Release the state of the utterance; the default is nothing to release."""
        return None


class Engine(ABC):
    """One loaded model. `languages` are the codes the engine serves; `auto` is always allowed."""

    name: ClassVar[str]
    languages: ClassVar[frozenset[str]]
    default_language: ClassVar[str]

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    def transcribe(self, audio: Path, *, language: str | None, vad_filter: bool) -> Transcript:
        """Recognise `audio` (a 16 kHz mono WAV). `language` is None for `auto`."""

    def open_stream(self, language: str | None, context_ms: int, step_ms: int = 0) -> StreamSession:
        """Open a dictation; the default is an engine that streams nothing.

        `context_ms` is the look-ahead of an engine that streams natively; `step_ms` is how often an
        engine without one recognises the window so far (whisper, FTR.NAB.CHAT-0007 R3); 0 — the
        engine's own choice.
        """
        raise StreamNotSupported(f"the {self.name} engine has no streaming mode")

    def close(self) -> None:
        """Release the model; the default is nothing to release."""
        return None
