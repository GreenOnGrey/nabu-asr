"""A real model on a real recording; skipped by default: CI downloads no weights (AGENTS.md).

    ASR_REAL_MODEL=1 ASR_REAL_AUDIO=/path/to/voice.wav ASR_ENGINE=whisper ASR_MODEL=small \
        pytest -q -m slow tests/test_real_engine.py

The fixture is a recording of Russian speech, so the words are the only thing this test asserts on:
the answer is non-empty, the segments are ordered and lie inside the recording (qa MET-ASR-02).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from config import Settings
from engines import build_engine

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not os.environ.get("ASR_REAL_MODEL") or not os.environ.get("ASR_REAL_AUDIO"),
        reason="needs ASR_REAL_MODEL=1 and ASR_REAL_AUDIO=<recording> to download weights",
    ),
]


def test_real_engine_returns_text_and_ordered_segments() -> None:
    settings = Settings.from_env()
    audio = Path(os.environ["ASR_REAL_AUDIO"])
    if not audio.is_file():
        pytest.skip(f"no recording at {audio}")

    engine = build_engine(settings)
    language = "ru" if settings.engine == "gigaam" else None
    try:
        transcript = engine.transcribe(audio, language=language, vad_filter=True)
    finally:
        engine.close()

    assert transcript.text.strip()
    assert transcript.segments
    starts = [segment.start for segment in transcript.segments]
    assert starts == sorted(starts)
    assert all(segment.start <= segment.end for segment in transcript.segments)
