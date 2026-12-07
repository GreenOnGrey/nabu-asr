"""The GigaAM engine: v4 RNN-T or CTC (`gigaam`), ru and en only (tech §2).

GigaAM is an option of the stand (arch A11): the checkpoint revision is the revision of the
`gigaam` package pinned in pyproject.toml, the weights are downloaded to ASR_MODEL_PATH on the
first start.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from config import Settings

from . import LANGUAGES, Segment, Transcript
from .base import Engine, EngineNotInstalled, StreamNotSupported, StreamSession

log = logging.getLogger("nabu_asr")


class GigaamEngine(Engine):
    name = "gigaam"
    languages = LANGUAGES["gigaam"]
    # GigaAM v4 does not detect a language on its own: `auto` takes its own, Russian.
    default_language = "ru"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings.model)
        try:
            import gigaam
        except ImportError as exc:  # the image without the extra still answers /healthz
            raise EngineNotInstalled(
                "the gigaam engine needs the 'gigaam' extra: pip install 'nabu-asr[gigaam]'"
            ) from exc
        if settings.revision:
            # ASR_MODEL_REVISION is a revision of the weights of Whisper (a Hugging Face revision);
            # the checkpoint of GigaAM is the pinned commit of the package.
            log.warning(
                "ASR_MODEL_REVISION=%s is not used by the gigaam engine: its checkpoint is the "
                "commit of the package pinned in pyproject.toml",
                settings.revision,
            )
        self._model = gigaam.load_model(self.model, download_root=str(settings.model_path))

    def transcribe(self, audio: Path, *, language: str | None, vad_filter: bool) -> Transcript:
        # The long-form inference of GigaAM segments the recording with its own VAD, so a long
        # meeting goes through it whole; `vad_filter` is a flag of the neutral contract, not of
        # this engine.
        del vad_filter
        result = self._model.transcribe_longform(
            str(audio),
            language=language or self.default_language,
        )
        # The v4 models are dual-head: the end-to-end head is the text, the raw head the same in
        # characters of the model. The older single-head models return the result itself.
        head = _head_of(result)
        if head is None:
            raise RuntimeError("the model returned no head")
        pieces = tuple(
            Segment(start=float(segment.start), end=float(segment.end), text=segment.text.strip())
            for segment in head.segments
        )
        text = _text_of(head, pieces)
        return Transcript(
            text=text,
            segments=pieces,
            language=language or self.default_language,
            engine=self.name,
            model=self.model,
        )

    def open_stream(self, language: str | None, context_ms: int, step_ms: int = 0) -> StreamSession:
        del step_ms  # the model streams natively: the window is its own, not a re-recognition step
        # The dual-head v4 models stream with a saved context; an older single-head checkpoint has
        # none, and the attempt names the reason instead of inventing one.
        resolved = language or self.default_language
        return _GigaamStream(self._model, resolved, context_ms, self.model)


class _GigaamStream(StreamSession):
    """A dictation of the GigaAM model: a packet in, the text of the utterance so far out.

    `transcribe_partial` answers the new text of a packet, not the utterance (its `_publish`
    returns `text[len(state.published):]`), so the session accumulates the raw answers itself;
    the accumulator is the text so far (FTR.NAB.CHAT-0007 R1, tech §2).
    """

    def __init__(self, model: Any, language: str, context_ms: int, name: str) -> None:
        import gigaam
        import torch

        self._torch = torch
        try:
            self._stream = gigaam.GigaAMStreaming(model, context_ms, language=language)
        except ValueError as exc:
            # The frontend of the checkpoint cannot stream (a 2-D subsampling or a centred window).
            raise StreamNotSupported(f"the gigaam model {name} does not stream: {exc}") from exc
        self._sample_rate = self._stream.sample_rate
        self._text = ""

    @property
    def seconds(self) -> float:
        return self._stream._samples / self._sample_rate

    def feed(self, pcm: bytes) -> str:
        wave = self._torch.frombuffer(bytearray(pcm), dtype=self._torch.int16)
        return self._accumulate(
            self._stream.transcribe_partial(wave.to(self._torch.float32) / 32768.0)
        )

    def finish(self) -> str:
        empty = self._torch.empty(0, dtype=self._torch.float32)
        return self._accumulate(self._stream.transcribe_partial(empty, final=True))

    def _accumulate(self, result: Any) -> str:
        # The answer is a character-continuation of the published text: it is appended as it is,
        # never stripped, or the space that starts a word would be lost. The package rstrips the
        # replacement character of an unfinished symbol, so only the final packet can end with one.
        self._text += _head_raw(result)
        return self._text.strip().rstrip("\ufffd").strip()


def _head_of(result: Any) -> Any:
    """The head of the engine answer: the end-to-end one of a dual model, else the only one."""
    if isinstance(result, dict):
        return result.get("e2e") or next(iter(result.values()), None)
    return result


def _head_raw(result: Any) -> str:
    """The answer of the engine head, its whitespace untouched: a packet answer is a piece."""
    head = _head_of(result)
    if head is None:
        return ""
    text = getattr(head, "text", "")
    return text if isinstance(text, str) else ""


def _text_of(head: Any, pieces: tuple[Segment, ...]) -> str:
    """The whole text of the head: its own when the version has it, otherwise joined segments."""
    text = getattr(head, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    return " ".join(piece.text for piece in pieces if piece.text).strip()
