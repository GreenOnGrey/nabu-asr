"""Live dictation over a WebSocket (FTR.NAB.CHAT-0007 R1): no weights, a fake engine.

FTR.NAB.CHAT-0007 qa: STR-01, STR-02, STR-03, STR-04.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator

import pytest
import uvicorn
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect
from websockets.sync.client import connect

from app import create_app
from config import Settings
from tests.fake_engine import FakeEngine, copy_decoder

FRAME = b"\x00\x01" * 1600  # 0.1 s of 16 kHz mono s16le


@pytest.fixture
def streamed() -> Iterator[tuple[TestClient, FakeEngine, FakeEngine]]:
    """The lane engine, the dictation engine and the app that serves both."""
    lane, dictation = FakeEngine("fake-1"), FakeEngine("fake-stream")
    settings = Settings.from_env({"ASR_ENGINE": "whisper", "ASR_STREAM_ENGINE": "gigaam"})
    with TestClient(
        create_app(
            engine=lane,
            settings=settings,
            decoder=copy_decoder,
            stream_engine=dictation,
        )
    ) as client:
        yield client, lane, dictation


# STR-01
def test_dictation_answers_the_text_so_far(
    streamed: tuple[TestClient, FakeEngine, FakeEngine],
) -> None:
    """Every frame with enough samples answers the utterance so far; the last one is final."""
    client, _, dictation = streamed

    with client.websocket_connect("/asr/stream?language=ru") as ws:
        ws.send_bytes(FRAME)
        first = ws.receive_json()
        assert first == {"text": "проверка", "final": False}
        ws.send_bytes(FRAME)
        second = ws.receive_json()
        assert second == {"text": "проверка диктовки", "final": False}
        ws.send_text('{"stop": true}')
        final = ws.receive_json()

    assert final == {"text": "проверка диктовки", "final": True}
    assert dictation.streams == [("ru", 640, 0)]
    assert dictation.stream.finished
    assert dictation.stream.closed
    assert dictation.stream.samples == 3200


# STR-01: the language of the session is the model's own when the client asks for none
def test_dictation_uses_the_language_of_the_engine_by_default(
    streamed: tuple[TestClient, FakeEngine, FakeEngine],
) -> None:
    """`auto` asks the model for its own language, which the session answers on its own."""
    client, _, dictation = streamed

    with client.websocket_connect("/asr/stream") as ws:
        ws.send_bytes(FRAME)
        ws.receive_json()
        ws.send_text('{"stop": true}')
        ws.receive_json()

    assert dictation.streams == [(None, 640, 0)]


# STR-02
def test_dictation_refuses_a_language_the_engine_does_not_serve(
    streamed: tuple[TestClient, FakeEngine, FakeEngine],
) -> None:
    """The refusal is the failed handshake: the site records a file at once (tech §2.1, A12)."""
    client, _, dictation = streamed

    sent = client.websocket_connect("/asr/stream?language=de")
    with pytest.raises(WebSocketDisconnect) as refused, sent as ws:
        ws.receive_json()

    assert refused.value.code == 1008
    assert dictation.streams == []


# STR-03
def test_dictation_needs_a_dictation_engine(
    client: TestClient,
) -> None:
    """A stand without dictation refuses the handshake, not a broken session (R4)."""
    sent = client.websocket_connect("/asr/stream?language=ru")
    with pytest.raises(WebSocketDisconnect) as refused, sent as ws:
        ws.receive_json()

    assert refused.value.code == 1013


# STR-04
def test_healthz_names_the_dictation_engine(
    streamed: tuple[TestClient, FakeEngine, FakeEngine],
) -> None:
    """The lane is ready on its own engine; the dictation engine is reported beside it."""
    client, _, _ = streamed

    body = client.get("/healthz").json()

    assert body["ok"] is True
    assert body["stream"] == {
        "ok": True,
        "engine": "fake",
        "model": "fake-stream",
        "languages": ["en", "ru"],
    }


# FTR.NAB.CHAT-0007 R3: an engine without a streaming mode dictates by windows (the tests give the
# recogniser itself: no weights, no ffmpeg).
def test_chunked_dictation_keeps_closed_windows_and_repeats_the_open_one() -> None:
    from engines.whisper import _ChunkedStream

    calls: list[tuple[int, str | None]] = []

    def recognise(pcm: bytes, language: str | None) -> str:
        calls.append((len(pcm), language))
        return ("one", "two", "three", "four")[len(calls) - 1]

    stream = _ChunkedStream(recognise, "ru", step_ms=100, max_window_s=0.2)
    frame = b"\x00\x00" * 1600  # 0.1 s

    assert stream.feed(frame) == "one"
    assert stream.feed(frame) == "two"  # the open window is recognised as a whole
    assert stream.feed(frame) == "two three"  # the closed window stays
    # the open window is recognised once more: its words replace the earlier reading of it
    assert stream.finish() == "two four"
    assert all(language == "ru" and size >= 3200 for size, language in calls)


def test_step_of_a_chunked_dictation_is_a_setting() -> None:
    """ASR_STREAM_STEP_MS reaches the engine; the default is the engine's own step."""
    settings = Settings.from_env({"ASR_ENGINE": "whisper", "ASR_STREAM_ENGINE": "whisper"})
    assert settings.stream_step_ms == 0
    slow = Settings.from_env({"ASR_STREAM_ENGINE": "whisper", "ASR_STREAM_STEP_MS": "1500"})
    assert slow.stream_step_ms == 1500


def test_uvicorn_serves_the_dictation_stream() -> None:
    """STR-01: uvicorn answers a WebSocket handshake with the installed websockets library.

    Without one the handshake of /asr/stream is answered with 404 while /healthz stays green; the
    TestClient speaks ASGI directly and does not see the difference.
    """

    async def echo(ws: WebSocket) -> None:
        await ws.accept()
        await ws.send_text("ok")
        await ws.close()

    app = Starlette(routes=[WebSocketRoute("/ws", echo)])
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            if time.monotonic() > deadline:
                raise AssertionError("uvicorn did not start")
            time.sleep(0.01)
        with connect(f"ws://127.0.0.1:{port}/ws", open_timeout=5) as client:
            assert client.recv() == "ok"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
