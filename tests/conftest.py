"""Fixtures of the contract tests: an app with the fake engine, no weights and no ffmpeg."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app import create_app
from tests.fake_engine import FakeEngine, copy_decoder


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def client(engine: FakeEngine) -> Iterator[TestClient]:
    with TestClient(create_app(engine=engine, decoder=copy_decoder)) as test_client:
        yield test_client


@pytest.fixture
def voice() -> tuple[str, bytes, str]:
    """A multipart part of a recording; its bytes are never decoded by the fake engine."""
    return ("voice.wav", b"RIFF" + b"\x00" * 60, "audio/wav")
