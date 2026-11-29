"""Responses of the contract (nabu-asr.openapi.yaml, FTR.NAB.MEM-0003 tech §2)."""

from __future__ import annotations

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


class ErrorOut(BaseModel):
    code: str
    message: str
