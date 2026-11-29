"""The Whisper engine: faster-whisper (CTranslate2), the default of both lanes (arch A11).

The model and the revision are a deploy choice; the weights are downloaded to ASR_MODEL_PATH on the
first start and are not in the image.
"""

from __future__ import annotations

import tempfile
import wave
from collections.abc import Callable
from pathlib import Path

from config import Settings

from . import LANGUAGES, Segment, Transcript
from .base import Engine, EngineNotInstalled, StreamSession

# The rate of the dictation of the site: the browser resamples, the service expects one rate.
SAMPLE_RATE = 16000
# How often a window of a whisper dictation is recognised (FTR.NAB.CHAT-0007 R3): about two seconds
# is the delay a user reads as "live"; a longer step saves CPU and loses the feel of a talk.
DEFAULT_STEP_MS = 2000
# The window grows to this length and is then closed: the beginning never goes back to the model, so
# a long dictation costs one recognition of a window, not of everything said so far.
MAX_WINDOW_S = 12.0


class WhisperEngine(Engine):
    name = "whisper"
    languages = LANGUAGES["whisper"]
    # Whisper detects the language, but a Russian recording is the common case of the stand.
    default_language = "ru"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings.model)
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:  # the image without the extra still answers /healthz
            raise EngineNotInstalled(
                "the whisper engine needs the 'whisper' extra: pip install 'nabu-asr[whisper]'"
            ) from exc
        # The lanes are CPU-only (arch §4): int8 keeps a two-hour meeting within the lane's limits.
        self._model = WhisperModel(
            settings.model,
            device="cpu",
            compute_type="int8",
            download_root=str(settings.model_path),
            revision=settings.revision,
        )

    def transcribe(self, audio: Path, *, language: str | None, vad_filter: bool) -> Transcript:
        segments, info = self._model.transcribe(
            str(audio),
            language=language,
            vad_filter=vad_filter,
            beam_size=5,
            # A meeting repeats itself; without this Whisper loops on a phrase of a long recording.
            condition_on_previous_text=False,
        )
        pieces = tuple(
            Segment(start=float(segment.start), end=float(segment.end), text=segment.text.strip())
            for segment in segments
        )
        text = " ".join(piece.text for piece in pieces if piece.text).strip()
        detected = getattr(info, "language", None) or language or self.default_language
        return Transcript(
            text=text,
            segments=pieces,
            language=detected,
            engine=self.name,
            model=self.model,
        )

    def open_stream(self, language: str | None, context_ms: int, step_ms: int = 0) -> StreamSession:
        # Whisper has no streaming mode: the dictation is cut into windows and recognised as files
        # (FTR.NAB.CHAT-0007 R3). The step of the window is the setting; the context of a native
        # stream does not apply here.
        del context_ms
        return _ChunkedStream(
            self._recognise_window,
            language or self.default_language,
            step_ms or DEFAULT_STEP_MS,
        )

    def _recognise_window(self, pcm: bytes, language: str | None) -> str:
        """One window of a dictation: a temporary WAV in, the text out; nothing is kept."""
        with tempfile.TemporaryDirectory(prefix="nabu-asr-stream-") as directory:
            path = Path(directory) / "window.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(SAMPLE_RATE)
                wav.writeframes(pcm)
            segments, _ = self._model.transcribe(
                str(path),
                language=language,
                vad_filter=False,
                beam_size=1,
                condition_on_previous_text=False,
            )
            return " ".join(part.text.strip() for part in segments if part.text.strip()).strip()


class _ChunkedStream(StreamSession):
    """A dictation of an engine without streaming: the window so far, recognised again and again.

    The text of a closed window stays; the open one is recognised as a whole on every step, so the
    tail may change its wording, as a native stream does. The window is closed at `max_window_s`.
    """

    def __init__(
        self,
        recognise: Callable[[bytes, str | None], str],
        language: str | None,
        step_ms: int,
        max_window_s: float = MAX_WINDOW_S,
    ) -> None:
        self._recognise = recognise
        self._language = language
        self._step = max(1, int(SAMPLE_RATE * step_ms / 1000)) * 2  # bytes of s16le
        self._max = int(SAMPLE_RATE * max_window_s) * 2
        self._committed = ""
        self._open = bytearray()
        self._text = ""

    def feed(self, pcm: bytes) -> str:
        self._open += pcm
        if len(self._open) < self._step:
            return self._text
        return self._flush(final=False)

    def finish(self) -> str:
        return self._flush(final=True)

    def _flush(self, final: bool) -> str:
        if not self._open:
            return self._text
        words = self._recognise(bytes(self._open), self._language).strip()
        self._text = _joined(self._committed, words)
        if final or len(self._open) >= self._max:
            # the window is closed: the model never hears its beginning again
            self._committed = self._text
            self._open.clear()
        return self._text


def _joined(head: str, tail: str) -> str:
    return f"{head} {tail}".strip() if head and tail else head or tail
