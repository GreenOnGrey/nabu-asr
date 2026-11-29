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
from .base import Engine, EngineNotInstalled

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
        head = result
        if isinstance(result, dict):
            head = result.get("e2e") or next(iter(result.values()), None)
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


def _text_of(head: Any, pieces: tuple[Segment, ...]) -> str:
    """The whole text of the head: its own when the version has it, otherwise joined segments."""
    text = getattr(head, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    return " ".join(piece.text for piece in pieces if piece.text).strip()
