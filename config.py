"""Configuration of the service (FTR.NAB.MEM-0003 tech §7).

The engine and the model are a deploy choice: they come from the environment, not from the image.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

# The engines of the image (tech §2).
ENGINES = ("whisper", "gigaam")
# The model of a lane when ASR_MODEL is empty: the live lane of the stand, the meeting lane.
DEFAULT_MODELS = {"whisper": "small", "gigaam": "v4_rnnt"}
# ASR_TIMEOUT: two hours — the length of the longest meeting.
DEFAULT_TIMEOUT = 7200.0
# ASR_MODEL_PATH: the volume of weights, downloaded on the first start.
DEFAULT_MODEL_PATH = Path("/models")
# ASR_STREAM_CONTEXT_MS: the look-ahead of a dictation, one of the windows the model knows
# (160, 320 or 640 ms): the longer the window, the better the text and the later it appears.
DEFAULT_STREAM_CONTEXT_MS = 640
# ASR_STREAM_SESSIONS: dictations one replica serves at once; each one keeps a state of its own.
DEFAULT_STREAM_SESSIONS = 2
# ASR_STREAM_MAX_SECONDS: the longest dictation; a longer one is closed with `timeout`.
DEFAULT_STREAM_MAX_SECONDS = 300.0

_DURATION = re.compile(r"(\d+(?:\.\d+)?)([smh]?)")
_UNITS = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0}


def parse_duration(value: str) -> float:
    """`7200`, `90m`, `2h` or `1h30m` as seconds."""
    text = value.strip().lower().replace(" ", "")
    seconds = 0.0
    position = 0
    for match in _DURATION.finditer(text):
        if match.start() != position:
            raise ValueError(f"invalid duration {value!r}")
        seconds += float(match.group(1)) * _UNITS[match.group(2)]
        position = match.end()
    if position != len(text) or seconds <= 0:
        raise ValueError(f"invalid duration {value!r}")
    return seconds


@dataclass(frozen=True, slots=True)
class Settings:
    """The environment of one process: the engine of the lane and the model of dictation."""

    engine: str
    model: str
    revision: str | None
    model_path: Path
    timeout: float
    # The lane of the deployment: live (voice) or batch (meetings), a metric label.
    lane: str
    # Live dictation (FTR.NAB.CHAT-0007 R3): an engine of its own, because Whisper does not stream.
    # An empty stream engine means the deployment serves no dictation.
    stream_engine: str | None = None
    stream_model: str = ""
    stream_context_ms: int = DEFAULT_STREAM_CONTEXT_MS
    stream_step_ms: int = 0
    stream_sessions: int = DEFAULT_STREAM_SESSIONS
    stream_max_seconds: float = DEFAULT_STREAM_MAX_SECONDS

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        values = os.environ if env is None else env
        engine = (values.get("ASR_ENGINE") or "whisper").strip().lower()
        if engine not in ENGINES:
            raise ValueError(f"ASR_ENGINE={engine!r}: expected one of {', '.join(ENGINES)}")
        model = (values.get("ASR_MODEL") or "").strip() or DEFAULT_MODELS[engine]
        revision = (values.get("ASR_MODEL_REVISION") or "").strip() or None
        model_path = Path((values.get("ASR_MODEL_PATH") or "").strip() or DEFAULT_MODEL_PATH)
        timeout = parse_duration(values.get("ASR_TIMEOUT") or str(DEFAULT_TIMEOUT))
        lane = (values.get("ASR_LANE") or "live").strip().lower()
        if lane not in ("live", "batch"):
            raise ValueError(f"ASR_LANE={lane!r}: expected live or batch")
        stream_engine = (values.get("ASR_STREAM_ENGINE") or "").strip().lower() or None
        if stream_engine is not None and stream_engine not in ENGINES:
            raise ValueError(
                f"ASR_STREAM_ENGINE={stream_engine!r}: expected one of {', '.join(ENGINES)}"
            )
        stream_model = (values.get("ASR_STREAM_MODEL") or "").strip() or DEFAULT_MODELS[
            stream_engine or engine
        ]
        stream_context_ms = _positive_int(
            "ASR_STREAM_CONTEXT_MS",
            (values.get("ASR_STREAM_CONTEXT_MS") or "").strip() or str(DEFAULT_STREAM_CONTEXT_MS),
        )
        stream_sessions = _positive_int(
            "ASR_STREAM_SESSIONS",
            (values.get("ASR_STREAM_SESSIONS") or "").strip() or str(DEFAULT_STREAM_SESSIONS),
        )
        stream_step_ms = _positive_int(
            "ASR_STREAM_STEP_MS", (values.get("ASR_STREAM_STEP_MS") or "").strip() or "0", zero=True
        )
        stream_max_seconds = parse_duration(
            (values.get("ASR_STREAM_MAX_SECONDS") or "").strip() or str(DEFAULT_STREAM_MAX_SECONDS)
        )
        return cls(
            engine=engine,
            model=model,
            revision=revision,
            model_path=model_path,
            timeout=timeout,
            lane=lane,
            stream_engine=stream_engine,
            stream_model=stream_model,
            stream_context_ms=stream_context_ms,
            stream_step_ms=stream_step_ms,
            stream_sessions=stream_sessions,
            stream_max_seconds=stream_max_seconds,
        )

    def stream(self) -> Settings | None:
        """The settings of the dictation engine, or None when the deployment serves no dictation."""
        if not self.stream_engine:
            return None
        return replace(self, engine=self.stream_engine, model=self.stream_model)


def _positive_int(name: str, value: str, zero: bool = False) -> int:
    """A whole number; `zero` allows 0 as "the engine's own choice" (ASR_STREAM_STEP_MS)."""
    try:
        number = int(value)
    except ValueError as exc:
        raise ValueError(f"{name}={value!r}: expected a positive integer") from exc
    if number < 0 or (number == 0 and not zero):
        raise ValueError(f"{name}={value!r}: expected a positive integer")
    return number
