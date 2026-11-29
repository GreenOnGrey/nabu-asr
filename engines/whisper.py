"""The Whisper engine: faster-whisper (CTranslate2), the default of both lanes (arch A11).

The model and the revision are a deploy choice; the weights are downloaded to ASR_MODEL_PATH on the
first start and are not in the image.
"""

from __future__ import annotations

from pathlib import Path

from config import Settings

from . import LANGUAGES, Segment, Transcript
from .base import Engine, EngineNotInstalled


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
