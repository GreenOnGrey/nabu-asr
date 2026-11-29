"""Responses of the contract (nabu-asr.openapi.yaml, FTR.NAB.MEM-0003 tech §2)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class SegmentOut(BaseModel):
    start: float
    end: float
    text: str


class TranscriptOut(BaseModel):
    text: str
    segments: list[SegmentOut]
    language: str
    engine: str
    model: str
    # The length of the recording: the end of its last segment (FTR.NAB.MEM-0003 tech §2).
    duration: float = 0.0


class ErrorOut(BaseModel):
    code: str
    message: str


class JobOut(BaseModel):
    """A recognition of the batch lane (tech §2): submitted, then polled, then done or failed."""

    id: str
    state: Literal["queued", "running", "done", "failed", "cancelled"]
    language: str
    submitted_at: str
    started_at: str | None = None
    finished_at: str | None = None
    # The transcript, once the job is done; the reason, once it failed.
    result: TranscriptOut | None = None
    error: ErrorOut | None = None


class StreamHealthOut(BaseModel):
    """The engine of live dictation; absent when the deployment serves none (CHAT-0007 R8)."""

    ok: bool
    engine: str
    model: str
    # The languages of the dictation engine: the site offers the stream only for them (R3).
    languages: list[str]


class HealthOut(BaseModel):
    ok: bool
    engine: str
    model: str
    stream: StreamHealthOut | None = None


class EngineModelsOut(BaseModel):
    engine: str
    models: list[str]


class ModelsOut(BaseModel):
    engines: list[EngineModelsOut]
