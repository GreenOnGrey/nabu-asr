"""Jobs of the lane: a meeting is submitted, then polled (FTR.NAB.MEM-0003 tech §2).

`POST /jobs` answers as soon as the audio is in the store, and the model reads it in the background;
`GET /jobs/{id}` tells whether the recognition is queued, running or done, and carries the text.
The state and the audio of a job live in S3, not in the pod: a job survives a restart of the pod
that took it, and a client that comes late still finds its result. The service keeps nothing else:
the audio is downloaded to a scratch directory, read there and deleted, and neither the audio nor
the text reaches the log.

One job at a time: a model of a process takes one recording, and the lanes get their capacity from
replicas (arch §4) — the batch lane stays one replica, or two pods would take the same job.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import shutil
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from starlette.concurrency import run_in_threadpool

import audio
from config import Settings
from engines.base import Transcript

from . import metrics
from .errors import AsrError
from .slot import EngineSlot

log = logging.getLogger("nabu_asr")

JobState = Literal["queued", "running", "done", "failed", "cancelled"]
# The states of a job that still needs the model; a finished job keeps its result until the TTL.
ACTIVE: tuple[str, ...] = ("queued", "running")
# How often the loop looks for expired jobs when the queue is empty.
EXPIRE_EVERY = 60.0

# The decoder of one upload: ffmpeg in the image, a copy in the contract tests.
Decoder = Callable[[Path, Path], None]


def now() -> str:
    """The clock of the contract: one ISO-8601 instant in UTC, sortable as a string."""
    return datetime.now(UTC).isoformat()


def _instant(value: str) -> float:
    return datetime.fromisoformat(value).timestamp()


@dataclass
class Job:
    """One submission and its recognition, as it is stored."""

    id: str
    state: JobState
    language: str
    key: str
    submitted_at: str
    size: int = 0
    started_at: str | None = None
    finished_at: str | None = None
    result: dict[str, Any] | None = None
    error: dict[str, str] | None = None

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "state": self.state,
            "language": self.language,
            "key": self.key,
            "size": self.size,
            "submitted_at": self.submitted_at,
        }
        for name in ("started_at", "finished_at", "result", "error"):
            value = getattr(self, name)
            if value is not None:
                data[name] = value
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Job:
        return cls(
            id=data["id"],
            state=data["state"],
            language=data.get("language", "auto"),
            key=data.get("key", ""),
            submitted_at=data["submitted_at"],
            size=int(data.get("size", 0)),
            started_at=data.get("started_at"),
            finished_at=data.get("finished_at"),
            result=data.get("result"),
            error=data.get("error"),
        )


class JobStore(Protocol):
    """Where the jobs live: S3 in the deployment, a dictionary in the contract tests."""

    async def put_audio(self, job: Job, source: Path) -> None: ...

    async def fetch_audio(self, job: Job, target: Path) -> None: ...

    async def drop_audio(self, job: Job) -> None: ...

    async def save(self, job: Job) -> None: ...

    async def load(self, job_id: str) -> Job | None: ...

    async def delete(self, job_id: str) -> None: ...

    async def active(self) -> list[Job]: ...

    async def bind(self, key: str, job_id: str) -> None: ...

    async def bound(self, key: str) -> str | None: ...

    async def expire(self, ttl: float) -> int: ...


class MemoryStore:
    """The store of the contract tests: the same contract, no object storage."""

    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.audio: dict[str, bytes] = {}
        self.keys: dict[str, str] = {}

    async def put_audio(self, job: Job, source: Path) -> None:
        self.audio[job.id] = source.read_bytes()

    async def fetch_audio(self, job: Job, target: Path) -> None:
        target.write_bytes(self.audio.get(job.id, b""))

    async def drop_audio(self, job: Job) -> None:
        self.audio.pop(job.id, None)

    async def save(self, job: Job) -> None:
        self.jobs[job.id] = Job.from_json(job.to_json())

    async def load(self, job_id: str) -> Job | None:
        job = self.jobs.get(job_id)
        return None if job is None else Job.from_json(job.to_json())

    async def delete(self, job_id: str) -> None:
        self.jobs.pop(job_id, None)
        self.audio.pop(job_id, None)
        for key, value in list(self.keys.items()):
            if value == job_id:
                del self.keys[key]

    async def active(self) -> list[Job]:
        jobs = [Job.from_json(job.to_json()) for job in self.jobs.values() if job.state in ACTIVE]
        return sorted(jobs, key=lambda job: job.submitted_at)

    async def bind(self, key: str, job_id: str) -> None:
        self.keys[key] = job_id

    async def bound(self, key: str) -> str | None:
        return self.keys.get(key)

    async def expire(self, ttl: float) -> int:
        now_seconds = time.time()
        gone = 0
        for job in list(self.jobs.values()):
            if job.state in ACTIVE:
                continue
            if now_seconds - _instant(job.submitted_at) > ttl:
                await self.delete(job.id)
                gone += 1
        return gone


class JobRunner:
    """The queue, the states and the one consumer of the lane."""

    def __init__(
        self,
        settings: Settings,
        slot: EngineSlot,
        store: JobStore,
        decode: Decoder,
        inference: asyncio.Lock,
    ) -> None:
        self.settings = settings
        self.slot = slot
        self.store = store
        self.decode = decode
        self.inference = inference
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._jobs: dict[str, Job] = {}
        self._task: asyncio.Task[None] | None = None
        self._expire: asyncio.Task[None] | None = None

    # --- the life of the process ------------------------------------------------------------------

    async def start(self) -> None:
        """Pick up what a previous pod left: a job is not lost with the pod that took it."""
        directory = self.settings.jobs_path
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
        for job in await self.store.active():
            if job.state == "running":
                # the pod that ran it is gone; the audio is still in the store, so it starts over
                job.state = "queued"
                job.started_at = None
                await self.store.save(job)
            self._take(job)
            log.info("job resumed id=%s state=%s", job.id, job.state)
        self._task = asyncio.create_task(self._run())
        self._expire = asyncio.create_task(self._expire_loop())

    async def stop(self) -> None:
        for task in (self._task, self._expire):
            if task is not None:
                task.cancel()
        for task in (self._task, self._expire):
            if task is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._task = self._expire = None

    # --- the contract -----------------------------------------------------------------------------

    async def submit(self, language: str, key: str, source: Path, size: int) -> Job:
        """Take a recording: the audio goes to the store, the answer names the job that reads it."""
        if key:
            known = await self._known(key)
            if known is not None:
                return known
        self._capacity(size)
        job = Job(
            id=uuid.uuid4().hex,
            state="queued",
            language=language,
            key=key,
            submitted_at=now(),
            size=size,
        )
        # The audio reaches the store before the answer: a client that lost the answer submits the
        # same key again and gets this job back instead of a second recognition.
        await self.store.put_audio(job, source)
        await self.store.save(job)
        if key:
            await self.store.bind(key, job.id)
        self._take(job)
        metrics.QUEUE_DEPTH.labels(self.settings.lane).inc()
        log.info("job submitted id=%s bytes=%d", job.id, size)
        return job

    async def get(self, job_id: str) -> Job | None:
        return await self.store.load(job_id)

    async def cancel(self, job_id: str) -> bool:
        """Drop a job: queued never starts, running loses its result, a done one is forgotten."""
        job = await self.store.load(job_id)
        if job is None:
            return False
        if job.state in ACTIVE:
            job.state = "cancelled"
            job.finished_at = now()
            await self.store.save(job)
            await self.store.drop_audio(job)
            self._forget(job.id)
            metrics.REQUESTS.labels(self.settings.lane, "cancelled").inc()
            metrics.JOBS_TOTAL.labels(self.settings.lane, "cancelled").inc()
            log.info("job cancelled id=%s", job.id)
        else:
            await self.store.delete(job_id)
        self._gauges()
        return True

    # --- the queue --------------------------------------------------------------------------------

    def _take(self, job: Job) -> None:
        self._jobs[job.id] = job
        self._queue.put_nowait(job.id)
        self._gauges()

    def _forget(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self._gauges()

    def _gauges(self) -> None:
        lane = self.settings.lane
        for state in ("queued", "running", "done", "failed", "cancelled"):
            count = sum(1 for job in self._jobs.values() if job.state == state)
            metrics.JOBS.labels(lane, state).set(count)

    def _capacity(self, size: int) -> None:
        """The queue is bounded: a meeting that does not fit waits for the next attempt."""
        used = sum(job.size for job in self._jobs.values())
        if len(self._jobs) >= self.settings.jobs_max or used + size > self.settings.jobs_max_bytes:
            raise AsrError(429, "queue_full", "the lane is busy: the recording waits for its turn")

    async def _known(self, key: str) -> Job | None:
        job_id = await self.store.bound(key)
        if job_id is None:
            return None
        job = await self.store.load(job_id)
        if job is None:
            return None
        if job.state in ACTIVE:
            return job
        if job.state == "cancelled" or job.finished_at is None:
            return None
        if time.time() - _instant(job.finished_at) < self.settings.jobs_ttl:
            return job
        return None

    async def _run(self) -> None:
        while True:
            job_id = await self._queue.get()
            job = self._jobs.get(job_id)
            if job is None:
                continue
            try:
                await self._process(job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning(
                    "job failed outside the model: %s: %s", type(exc).__name__, str(exc)[:400]
                )
                await self._finish(
                    job, error={"code": "internal", "message": "the job could not be run"}
                )

    async def _process(self, job: Job) -> None:
        lane = self.settings.lane
        stored = await self.store.load(job.id)
        if stored is None or stored.state != "queued":
            self._forget(job.id)
            return
        started = time.monotonic()
        metrics.QUEUE_SECONDS.labels(lane).observe(time.time() - _instant(job.submitted_at))
        metrics.QUEUE_DEPTH.labels(lane).dec()
        job.state = "running"
        job.started_at = now()
        await self.store.save(job)
        self._gauges()
        workdir = Path(tempfile.mkdtemp(dir=self.settings.jobs_path, prefix="job-"))
        transcript: Transcript | None = None
        try:
            async with asyncio.timeout(self.settings.timeout):
                source = workdir / "audio"
                await self.store.fetch_audio(job, source)
                wav = workdir / "audio.wav"
                await run_in_threadpool(self.decode, source, wav)
                source.unlink(missing_ok=True)
                engine_now = await self.slot.get()
                if engine_now is None:
                    raise AsrError(500, "engine_unavailable", "the recognition model is not loaded")
                async with self.inference:
                    inferring = time.monotonic()
                    transcript = await run_in_threadpool(
                        engine_now.transcribe,
                        wav,
                        language=None if job.language == "auto" else job.language,
                        vad_filter=True,
                    )
                    metrics.PROCESSING_SECONDS.labels(lane).observe(time.monotonic() - inferring)
        except TimeoutError:
            log.warning("job timed out after %.0fs", self.settings.timeout)
            await self._finish(
                job,
                error={"code": "timeout", "message": "the recording took longer than ASR_TIMEOUT"},
            )
        except audio.AudioError:
            await self._finish(
                job,
                error={"code": "audio_invalid", "message": "the recording could not be decoded"},
            )
        except AsrError as exc:
            await self._finish(job, error={"code": exc.code, "message": exc.message})
        except Exception as exc:
            log.warning("job recognition failed: %s: %s", type(exc).__name__, str(exc)[:400])
            await self._finish(
                job,
                error={
                    "code": "recognition_failed",
                    "message": "the recording could not be recognised",
                },
            )
        else:
            assert transcript is not None
            await self._finish(job, result=_serialise(transcript))
            metrics.AUDIO_SECONDS.labels(lane).observe(_duration(transcript))
            log.info(
                "job recognised id=%s engine=%s model=%s seconds=%.1f segments=%d language=%s",
                job.id,
                transcript.engine,
                transcript.model,
                time.monotonic() - started,
                len(transcript.segments),
                transcript.language,
            )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
            metrics.REQUEST_SECONDS.labels(lane).observe(time.monotonic() - started)
            self._forget(job.id)

    async def _finish(
        self,
        job: Job,
        result: dict[str, Any] | None = None,
        error: dict[str, str] | None = None,
    ) -> None:
        """Save the end of a job, unless the client dropped it while the model was reading."""
        stored = await self.store.load(job.id)
        if stored is None or stored.state == "cancelled":
            await self.store.drop_audio(job)
            return
        job.state = "failed" if error is not None else "done"
        job.finished_at = now()
        job.result = result
        job.error = error
        await self.store.save(job)
        await self.store.drop_audio(job)
        outcome = "failed" if error is not None else "ok"
        if error is not None and error["code"] in ("timeout", "audio_invalid"):
            outcome = error["code"]
        metrics.REQUESTS.labels(self.settings.lane, outcome).inc()
        metrics.JOBS_TOTAL.labels(self.settings.lane, outcome).inc()

    async def _expire_loop(self) -> None:
        while True:
            try:
                gone = await self.store.expire(self.settings.jobs_ttl)
                if gone:
                    log.info("jobs expired count=%d", gone)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("jobs: expiry failed: %s", type(exc).__name__)
            await asyncio.sleep(EXPIRE_EVERY)


def _serialise(transcript: Transcript) -> dict[str, Any]:
    """The transcript of the contract: text, segments, language, engine, model, duration."""
    return {
        "text": transcript.text,
        "segments": [
            {"start": segment.start, "end": segment.end, "text": segment.text}
            for segment in transcript.segments
        ],
        "language": transcript.language,
        "engine": transcript.engine,
        "model": transcript.model,
        "duration": _duration(transcript),
    }


def _duration(transcript: Transcript) -> float:
    return transcript.segments[-1].end if transcript.segments else 0.0


def key_of(value: str) -> str:
    """The idempotency key in the shape of an object name: a meeting id stays a meeting id."""
    if (
        value
        and len(value) <= 120
        and all(character.isalnum() or character in "-_./:" for character in value)
    ):
        return value
    return hashlib.sha256(value.encode()).hexdigest()
