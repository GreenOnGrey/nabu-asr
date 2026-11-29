"""The FastAPI application of nabu-asr (FTR.NAB.MEM-0003 tech §2, nabu-asr.openapi.yaml).

POST /asr is the one contract of both lanes; POST /jobs, GET /jobs/{id} and DELETE /jobs/{id} are
the recognition of a meeting — submitted, polled, cancellable. GET /healthz and GET /models tell the
deployment and nabu-core what the process serves, and WS /asr/stream is the dictation of the live
lane (FTR.NAB.CHAT-0007 R1). The service keeps nothing of its own: the recording of a request lives
in a temporary directory, the state of a dictation dies with its session, and the job of a meeting
lives in S3. Neither the audio nor the text reaches the log.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Header, Query, Request, Response, UploadFile, WebSocket
from fastapi.responses import JSONResponse
from minio.error import S3Error
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.concurrency import run_in_threadpool

import audio
from config import Settings
from engines import AUTO_LANGUAGE, CATALOG
from engines.base import Engine, Transcript

from . import metrics
from .errors import AsrError
from .jobs import Decoder, JobRunner, JobStore
from .schemas import (
    EngineModelsOut,
    ErrorOut,
    HealthOut,
    JobOut,
    ModelsOut,
    SegmentOut,
    StreamHealthOut,
    TranscriptOut,
)
from .slot import EngineSlot
from .store_s3 import S3Store
from .stream import handle as handle_stream

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("nabu_asr")

# The upload is streamed to disk in these pieces: a meeting of 500 MB never sits in memory whole.
_CHUNK = 1024 * 1024


def create_app(
    engine: Engine | None = None,
    settings: Settings | None = None,
    decoder: Decoder | None = None,
    stream_engine: Engine | None = None,
    store: JobStore | None = None,
) -> FastAPI:
    """The app; the engines, `decoder` and `store` are the seams of the tests: fakes, a copy."""
    settings = settings or Settings.from_env()
    slot = EngineSlot(settings, engine)
    # Dictation runs an engine of its own: Whisper has no streaming mode, so a lane may serve both
    # (FTR.NAB.CHAT-0007 R3). An empty ASR_STREAM_ENGINE turns the route into a polite refusal.
    stream_settings = settings.stream()
    stream_slot = EngineSlot(stream_settings, stream_engine) if stream_settings else None
    # The replicas carry the capacity of the lane: a dictation beyond this count is refused.
    stream_gate = asyncio.Semaphore(settings.stream_sessions)
    decode = decoder or audio.decode_to_wav
    # One model of one process takes one recording at a time: the lanes get their capacity from
    # replicas (FTR.NAB.MEM-0003 arch §4), not from parallel calls into one model.
    inference = asyncio.Lock()
    # The jobs of a meeting live in S3 (tech §2): no address of the store — the lane serves none and
    # /jobs answers 503, which is the live lane of a stand without object storage.
    runner = None
    if settings.jobs() or store is not None:
        runner = JobRunner(settings, slot, store or S3Store(settings), decode, inference)

    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        slot.start()
        if stream_slot is not None:
            stream_slot.start()
        if runner is not None:
            await runner.start()
        try:
            yield
        finally:
            if runner is not None:
                await runner.stop()
            await slot.stop()
            if stream_slot is not None:
                await stream_slot.stop()

    app = FastAPI(
        title="nabu-asr",
        version="1.0.0",
        summary="Speech recognition of the stand: one contract, the Whisper and GigaAM engines.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.slot = slot
    app.state.stream_slot = stream_slot
    app.state.jobs = runner

    @app.exception_handler(AsrError)
    async def _asr_error(_: Request, exc: AsrError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status,
            content=ErrorOut(code=exc.code, message=exc.message).model_dump(),
        )

    @app.exception_handler(S3Error)
    async def _store_error(_: Request, exc: S3Error) -> JSONResponse:
        """The store is not answering: the client retries, the recognition has not started."""
        log.warning("store: %s: %s", exc.code, str(exc)[:200])
        return JSONResponse(
            status_code=503,
            content=ErrorOut(
                code="storage_unavailable", message="the store of the jobs is not answering"
            ).model_dump(),
        )

    @app.get(
        "/healthz",
        response_model=HealthOut,
        responses={503: {"model": HealthOut, "description": "The weights are not loaded yet"}},
    )
    async def healthz(response: Response) -> HealthOut:
        """Ready when the weights are loaded; the probes of the chart read the status code.

        A dictation engine loads beside the lane engine: its state is reported, and a failure of the
        second model does not fail the lane.
        """
        if not slot.ready:
            response.status_code = 503
        stream = None
        if stream_slot is not None:
            stream = StreamHealthOut(
                ok=stream_slot.ready,
                engine=stream_slot.name,
                model=stream_slot.model,
                languages=sorted(stream_slot.languages),
            )
        return HealthOut(ok=slot.ready, engine=slot.name, model=slot.model, stream=stream)

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        """The metrics of the lane for the scrape job of the stand (FTR.NAB.MEM-0003 R9)."""
        metrics.INFO.labels(settings.lane, slot.name, slot.model).set(1)
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/models", response_model=ModelsOut)
    async def models() -> ModelsOut:
        return ModelsOut(
            engines=[
                EngineModelsOut(engine=name, models=list(catalog))
                for name, catalog in CATALOG.items()
            ]
        )

    @app.websocket("/asr/stream")
    async def stream(ws: WebSocket) -> None:
        """Live dictation of the live lane: PCM in, the text of the utterance so far out (R1)."""
        await handle_stream(ws, settings, stream_slot, stream_gate)

    @app.post(
        "/asr",
        response_model=TranscriptOut,
        responses={
            422: {"model": ErrorOut, "description": "The engine does not serve the language"},
            500: {"model": ErrorOut, "description": "The recording could not be recognised"},
        },
    )
    async def transcribe(
        audio_file: Annotated[
            UploadFile, File(description="The recording, any format ffmpeg reads")
        ],
        language: Annotated[
            str,
            Query(
                description=(
                    "A language of the interface: auto, ru, en, de, es, fr, it, zh. "
                    "A language the engine does not serve is 422 language_unsupported."
                )
            ),
        ] = AUTO_LANGUAGE,
        output: Annotated[
            Literal["json"], Query(description="The only output of the contract")
        ] = "json",
        vad_filter: Annotated[
            bool, Query(description="Voice activity detection in front of the model")
        ] = True,
    ) -> TranscriptOut:
        """Recognise one recording: text, segments with timestamps, language, engine and model."""
        del output  # the only output of the contract; the parameter stays for its clients
        requested = language.strip().lower()
        if requested != AUTO_LANGUAGE and requested not in slot.languages:
            raise AsrError(
                422,
                "language_unsupported",
                f"the {slot.name} engine does not serve the language {requested!r}",
            )

        lane = settings.lane
        started = time.monotonic()
        metrics.QUEUE_DEPTH.labels(lane).inc()
        waiting = True
        result = "ok"
        transcript: Transcript | None = None
        try:
            async with asyncio.timeout(settings.timeout):
                engine_now = await slot.get()
                if engine_now is None:
                    raise AsrError(500, "engine_unavailable", "the recognition model is not loaded")
                with tempfile.TemporaryDirectory(prefix="nabu-asr-") as directory:
                    source = Path(directory) / "upload"
                    wav = Path(directory) / "audio.wav"
                    size = await _save_upload(audio_file, source)
                    if size == 0:
                        raise AsrError(422, "audio_invalid", "the recording is empty")
                    await run_in_threadpool(decode, source, wav)
                    queued = time.monotonic()
                    async with inference:
                        if waiting:
                            metrics.QUEUE_DEPTH.labels(lane).dec()
                            waiting = False
                            metrics.QUEUE_SECONDS.labels(lane).observe(time.monotonic() - queued)
                        inferring = time.monotonic()
                        transcript = await run_in_threadpool(
                            engine_now.transcribe,
                            wav,
                            language=None if requested == AUTO_LANGUAGE else requested,
                            vad_filter=vad_filter,
                        )
                        metrics.PROCESSING_SECONDS.labels(lane).observe(
                            time.monotonic() - inferring
                        )
        except TimeoutError as exc:
            result = "timeout"
            log.warning("recognition timed out after %.1fs", settings.timeout)
            raise AsrError(500, "timeout", "the recording took longer than ASR_TIMEOUT") from exc
        except audio.AudioError as exc:
            result = "audio_invalid"
            raise AsrError(422, "audio_invalid", "the recording could not be decoded") from exc
        except AsrError as exc:
            result = exc.code
            raise
        except Exception as exc:
            # The type and the message of a decoding failure, never the recording or its text.
            result = "recognition_failed"
            log.warning("recognition failed: %s: %s", type(exc).__name__, str(exc)[:400])
            raise AsrError(
                500, "recognition_failed", "the recording could not be recognised"
            ) from exc
        finally:
            if waiting:
                metrics.QUEUE_DEPTH.labels(lane).dec()
            metrics.REQUEST_SECONDS.labels(lane).observe(time.monotonic() - started)
            metrics.REQUESTS.labels(lane, result).inc()
            if transcript is not None and transcript.segments:
                metrics.AUDIO_SECONDS.labels(lane).observe(transcript.segments[-1].end)

        assert transcript is not None
        log.info(
            "recognised engine=%s model=%s bytes=%d seconds=%.1f segments=%d language=%s",
            transcript.engine,
            transcript.model,
            size,
            time.monotonic() - started,
            len(transcript.segments),
            transcript.language,
        )
        return TranscriptOut(
            text=transcript.text,
            segments=[
                SegmentOut(start=segment.start, end=segment.end, text=segment.text)
                for segment in transcript.segments
            ],
            language=transcript.language,
            engine=transcript.engine,
            model=transcript.model,
            duration=transcript.segments[-1].end if transcript.segments else 0.0,
        )

    @app.post(
        "/jobs",
        response_model=JobOut,
        status_code=202,
        responses={
            422: {"model": ErrorOut, "description": "The engine does not serve the language"},
            429: {"model": ErrorOut, "description": "The queue of the lane is full"},
            503: {"model": ErrorOut, "description": "The lane serves no jobs or has no store"},
        },
    )
    async def submit_job(
        audio_file: Annotated[
            UploadFile, File(description="The recording, any format ffmpeg reads")
        ],
        language: Annotated[
            str,
            Query(
                description=(
                    "A language of the interface: auto, ru, en, de, es, fr, it, zh. "
                    "A language the engine does not serve is 422 language_unsupported."
                )
            ),
        ] = AUTO_LANGUAGE,
        idempotency_key: Annotated[
            str,
            Header(
                alias="Idempotency-Key",
                description=(
                    "The key of the submission: the same key answers the same job instead of "
                    "recognising the audio twice."
                ),
            ),
        ] = "",
    ) -> JobOut:
        """Take a recording for the background: 202 once the audio is in the store (tech §2)."""
        if runner is None:
            await audio_file.close()
            raise AsrError(
                503,
                "jobs_unavailable",
                "the lane keeps no jobs: the store of the stand is not configured",
            )
        requested = language.strip().lower()
        if requested != AUTO_LANGUAGE and requested not in slot.languages:
            await audio_file.close()
            raise AsrError(
                422,
                "language_unsupported",
                f"the {slot.name} engine does not serve the language {requested!r}",
            )
        directory = Path(tempfile.mkdtemp(dir=settings.jobs_path, prefix="upload-"))
        source = directory / "upload"
        try:
            size = await _save_upload(audio_file, source)
            if size == 0:
                raise AsrError(422, "audio_invalid", "the recording is empty")
            job = await runner.submit(requested, idempotency_key, source, size)
        finally:
            source.unlink(missing_ok=True)
            directory.rmdir()
        return JobOut.model_validate(job.to_json())

    @app.get(
        "/jobs/{job_id}",
        response_model=JobOut,
        responses={
            404: {"model": ErrorOut, "description": "No such job: submit the recording again"}
        },
    )
    async def job_state(job_id: str) -> JobOut:
        """The state of a recording: queued, running, then done with the text or failed."""
        if runner is None:
            raise AsrError(503, "jobs_unavailable", "the lane keeps no jobs")
        job = await runner.get(job_id)
        if job is None:
            raise AsrError(404, "job_unknown", f"no job {job_id!r}")
        return JobOut.model_validate(job.to_json())

    @app.delete(
        "/jobs/{job_id}",
        status_code=204,
        responses={404: {"model": ErrorOut, "description": "No such job"}},
    )
    async def cancel_job(job_id: str) -> Response:
        """Drop a job: queued never starts, running loses its result (R3: cancel is free)."""
        if runner is None:
            raise AsrError(503, "jobs_unavailable", "the lane keeps no jobs")
        if not await runner.cancel(job_id):
            raise AsrError(404, "job_unknown", f"no job {job_id!r}")
        return Response(status_code=204)

    return app


async def _save_upload(upload: UploadFile, target: Path) -> int:
    """Stream the multipart file to disk; the upload never sits in memory whole."""
    size = 0
    try:
        with target.open("wb") as sink:
            while chunk := await upload.read(_CHUNK):
                sink.write(chunk)
                size += len(chunk)
    finally:
        await upload.close()
    return size
