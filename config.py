"""Configuration of the service (FTR.NAB.MEM-0003 tech §7).

The engine and the model are a deploy choice: they come from the environment, not from the image.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

# The engines of the image (tech §2).
ENGINES = ("whisper", "gigaam")
# The model of a lane when ASR_MODEL is empty: the live lane of the stand, the meeting lane.
DEFAULT_MODELS = {"whisper": "small", "gigaam": "v4_rnnt"}
# ASR_TIMEOUT: two hours — the length of the longest meeting.
DEFAULT_TIMEOUT = 7200.0
# ASR_MODEL_PATH: the volume of weights, downloaded on the first start.
DEFAULT_MODEL_PATH = Path("/models")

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
    """ASR_ENGINE, ASR_MODEL, ASR_MODEL_REVISION, ASR_TIMEOUT, ASR_MODEL_PATH and ASR_LANE."""

    engine: str
    model: str
    revision: str | None
    model_path: Path
    timeout: float
    # The lane of the deployment: live (voice) or batch (meetings), a metric label.
    lane: str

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
        return cls(
            engine=engine,
            model=model,
            revision=revision,
            model_path=model_path,
            timeout=timeout,
            lane=lane,
        )
