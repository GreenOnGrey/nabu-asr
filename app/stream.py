"""Live dictation over a WebSocket (FTR.NAB.CHAT-0007 R1, tech §2).

The browser sends 16 kHz mono s16le PCM in binary frames; after a frame with enough samples the
engine answers the text of the utterance so far (a cumulative text, not a piece), and the last
message is final. A text frame `{"stop": true}` ends the utterance; closing the socket does too.

The service keeps nothing: the state of a dictation lives in the session and dies with it, and
neither the audio nor the text reaches the log.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

from fastapi import WebSocket
from starlette.concurrency import run_in_threadpool

from config import Settings
from engines import AUTO_LANGUAGE
from engines.base import StreamNotSupported

from . import metrics
from .slot import EngineSlot

log = logging.getLogger("nabu_asr")

# The contract of the stream: the client resamples, the service expects one rate (tech §2).
SAMPLE_RATE = 16000


async def handle(
    ws: WebSocket,
    settings: Settings,
    stream_slot: EngineSlot | None,
    gate: asyncio.Semaphore,
) -> None:
    """Serve one dictation: open a session, feed it the frames, answer the text so far."""
    await ws.accept()
    if stream_slot is None:
        await _fail(ws, "stream_unavailable", "this deployment serves no dictation")
        return
    requested = (ws.query_params.get("language") or AUTO_LANGUAGE).strip().lower()
    if requested != AUTO_LANGUAGE and requested not in stream_slot.languages:
        await _fail(
            ws,
            "language_unsupported",
            f"the {stream_slot.name} engine does not serve the language {requested!r}",
            close_code=1008,
        )
        return
    if gate.locked():
        # The replicas carry the capacity of the lane (arch §4): a busy lane refuses, never queues.
        await _fail(ws, "stream_busy", "all dictations of this replica are busy", close_code=1013)
        return

    lane = settings.lane
    started = time.monotonic()
    samples = 0
    result = "closed"
    session = None
    text = ""
    metrics.STREAM_SESSIONS.labels(lane).inc()
    try:
        async with gate, asyncio.timeout(settings.stream_max_seconds):
            engine = await stream_slot.get()
            if engine is None:
                raise StreamNotSupported("the dictation model is not loaded")
            session = await run_in_threadpool(
                engine.open_stream,
                None if requested == AUTO_LANGUAGE else requested,
                settings.stream_context_ms,
                settings.stream_step_ms,
            )
            result = "ok"
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    result = "closed"
                    break
                data = message.get("bytes")
                if data:
                    samples += len(data) // 2
                    text = await run_in_threadpool(session.feed, data)
                    if text:
                        await ws.send_json({"text": text, "final": False})
                    continue
                control = _control(message.get("text"))
                if control is None:
                    result = "bad_request"
                    await _fail(ws, "bad_request", 'a text frame is {"stop": true}', 1008)
                    return
                if control:
                    break
            text = await run_in_threadpool(session.finish)
            await ws.send_json({"text": text, "final": True})
            await ws.close(1000)
    except TimeoutError:
        result = "timeout"
        log.warning("dictation timed out after %.0fs", settings.stream_max_seconds)
        await _fail(ws, "timeout", "the dictation took longer than ASR_STREAM_MAX_SECONDS")
    except StreamNotSupported as exc:
        result = "stream_unavailable"
        log.warning("dictation is not available: %s", str(exc)[:400])
        await _fail(ws, "stream_unavailable", "the model of the dictation does not stream", 1013)
    except Exception as exc:  # the client may also be gone: the answer is best effort
        result = "recognition_failed"
        log.warning("dictation failed: %s: %s", type(exc).__name__, str(exc)[:400])
        await _fail(ws, "recognition_failed", "the dictation could not be recognised")
    finally:
        if session is not None:
            await run_in_threadpool(session.close)
        metrics.STREAM_SESSIONS.labels(lane).dec()
        metrics.REQUESTS.labels(lane, result).inc()
        if samples:
            metrics.AUDIO_SECONDS.labels(lane).observe(samples / SAMPLE_RATE)
        log.info(
            "dictation engine=%s model=%s seconds=%.1f audio=%.1fs result=%s",
            stream_slot.name,
            stream_slot.model,
            time.monotonic() - started,
            samples / SAMPLE_RATE,
            result,
        )


def _control(frame: str | None) -> bool | None:
    """True for a stop, False for another valid control frame, None for a frame that is not JSON."""
    try:
        value = json.loads(frame or "")
    except (TypeError, ValueError):
        return None
    if not isinstance(value, dict):
        return None
    return value.get("stop") is True


async def _refuse(ws: WebSocket, code: str, close_code: int) -> None:
    """Refuse the handshake: the browser sees a failed upgrade and records a file instead (R4)."""
    log.info("dictation refused: %s", code)
    await ws.close(close_code)


async def _fail(ws: WebSocket, code: str, message: str, close_code: int = 1011) -> None:
    """Tell the client why the dictation ended; a socket already closed is not an error."""
    try:
        await ws.send_json({"error": {"code": code, "message": message}})
        await ws.close(close_code)
    except Exception:  # the client is gone or the close is already sent
        return
