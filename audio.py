"""Audio of one request: every upload is decoded to one 16 kHz mono WAV.

Both engines take the same input, so the contract never sees a format of an engine (FTR.NAB.MEM-0003
tech §2). The recording lives in a temporary directory of one request and is deleted with it.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

log = logging.getLogger("nabu_asr")

# The rate of both families of models and of the VAD inside them.
SAMPLE_RATE = 16_000


class AudioError(Exception):
    """The upload is not audio the service can decode. The message never carries the audio."""


def decode_to_wav(source: Path, target: Path, *, timeout: float = 600.0) -> None:
    """Decode `source` (any container ffmpeg reads) to a 16 kHz mono WAV at `target`."""
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "wav",
        str(target),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, timeout=timeout, check=False)
    except FileNotFoundError as exc:
        raise AudioError("ffmpeg is not installed") from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioError("ffmpeg timed out") from exc
    if completed.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        # The stderr of ffmpeg names the file and the codec, never the speech; it goes to the log.
        log.debug("ffmpeg failed with code %s: %s", completed.returncode, completed.stderr[-400:])
        raise AudioError(f"ffmpeg failed with code {completed.returncode}")
