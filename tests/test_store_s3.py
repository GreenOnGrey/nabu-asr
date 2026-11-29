"""The store of the jobs in S3 (FTR.NAB.MEM-0003 tech §2) with a fake client: no bucket in a test.

The naming of the objects, the takeover of a job of a dead pod and the expiry of a result are what
the service relies on; the client of S3 itself is the library.
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from minio.error import S3Error

from app.jobs import Job
from app.store_s3 import S3Store
from config import Settings


class Response:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def close(self) -> None:
        return None

    def release_conn(self) -> None:
        return None


class Object:
    def __init__(self, name: str) -> None:
        self.object_name = name


class FakeClient:
    """The surface of Minio the store uses: objects in a dictionary."""

    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, datetime]] = {}
        self.exists = True

    def put_object(self, bucket: str, name: str, data, length: int, content_type: str = "") -> None:
        self.objects[name] = (data.read(), datetime.now(UTC))

    def fput_object(self, bucket: str, name: str, path: str) -> None:
        self.objects[name] = (Path(path).read_bytes(), datetime.now(UTC))

    def fget_object(self, bucket: str, name: str, path: str) -> None:
        Path(path).write_bytes(self.objects[name][0])

    def get_object(self, bucket: str, name: str) -> Response:
        if name not in self.objects:
            raise S3Error(None, "NoSuchKey", "no key", name, "r", "h")
        return Response(self.objects[name][0])

    def remove_object(self, bucket: str, name: str) -> None:
        self.objects.pop(name, None)

    def list_objects(self, bucket: str, prefix: str = "", recursive: bool = False):
        return [Object(name) for name in sorted(self.objects) if name.startswith(prefix)]

    def stat_object(self, bucket: str, name: str):
        if name not in self.objects:
            raise S3Error(None, "NoSuchKey", "no key", name, "r", "h")

        class Stat:
            last_modified = self.objects[name][1]

        return Stat()

    def bucket_exists(self, bucket: str) -> bool:
        return self.exists


@pytest.fixture
def s3() -> S3Store:
    return S3Store(
        Settings.from_env({"ASR_LANE": "batch", "S3_ENDPOINT": "s3:8333", "S3_BUCKET": "nabu"}),
        client=FakeClient(),
    )


def client(store: S3Store) -> FakeClient:
    return store.client


def a_job(job_id: str = "j1", state: str = "queued") -> Job:
    return Job(
        id=job_id,
        state=state,
        language="ru",
        key="m-1/1",
        submitted_at="2026-11-30T09:00:00+00:00",
    )


# MET-JOB-01: the state and audio live under `<prefix>/jobs/<id>/`, the key under `<prefix>/keys/`.
def test_the_objects_of_a_job_are_named_after_it(s3: S3Store, tmp_path: Path) -> None:
    job = a_job()
    audio = tmp_path / "audio"
    audio.write_bytes(b"RIFF")

    asyncio.run(s3.put_audio(job, audio))
    asyncio.run(s3.save(job))
    asyncio.run(s3.bind(job.key, job.id))

    assert sorted(client(s3).objects) == [
        "asr/jobs/j1/audio",
        "asr/jobs/j1/state.json",
        "asr/keys/m-1/1",
    ]
    loaded = asyncio.run(s3.load(job.id))
    assert loaded is not None and loaded.state == "queued"
    assert asyncio.run(s3.bound(job.key)) == "j1"


# MET-JOB-03: queued and running jobs of a previous pod are what the lane picks up.
def test_a_job_of_a_dead_pod_is_active(s3: S3Store) -> None:
    asyncio.run(s3.save(a_job("j1")))
    asyncio.run(s3.save(a_job("j2", "running")))
    asyncio.run(s3.save(a_job("j3", "done")))

    assert [job.id for job in asyncio.run(s3.active())] == ["j1", "j2"]


# MET-JOB-04: a result older than the TTL goes with its audio.
def test_an_old_result_is_expired(s3: S3Store) -> None:
    job = a_job()
    asyncio.run(s3.save(job))
    asyncio.run(s3.bind(job.key, job.id))
    job.state = "done"
    job.finished_at = "2026-01-01T00:00:00+00:00"
    asyncio.run(s3.save(job))

    assert asyncio.run(s3.expire(ttl=3600)) == 1
    assert "asr/jobs/j1/state.json" not in client(s3).objects


# An upload that never became a job: the audio of a pod that died between the two writes.
def test_the_audio_of_a_crash_is_expired(s3: S3Store, tmp_path: Path) -> None:
    audio = tmp_path / "audio"
    audio.write_bytes(b"RIFF")
    asyncio.run(s3.put_audio(a_job(), audio))
    name = "asr/jobs/j1/audio"
    client(s3).objects[name] = (client(s3).objects[name][0], datetime.fromtimestamp(1, UTC))

    asyncio.run(s3.expire(ttl=time.time() - 1))
    assert name not in client(s3).objects


# A missing state is `None`, never an exception: the caller submits the audio again.
def test_an_empty_object_is_not_a_job(s3: S3Store) -> None:
    assert asyncio.run(s3.load("nope")) is None
    assert asyncio.run(s3.bound("nope")) is None


def test_a_deleted_job_takes_its_key(s3: S3Store) -> None:
    job = a_job()
    asyncio.run(s3.save(job))
    asyncio.run(s3.bind(job.key, job.id))

    asyncio.run(s3.delete(job.id))

    assert client(s3).objects == {}


def test_the_bucket_must_exist(s3: S3Store) -> None:
    asyncio.run(s3.check())

    client(s3).exists = False
    with pytest.raises(RuntimeError):
        asyncio.run(s3.check())


def test_saving_and_reading_keep_the_transcript(s3: S3Store) -> None:
    job = a_job(state="done")
    job.result = {
        "text": "привет",
        "segments": [],
        "language": "ru",
        "engine": "gigaam",
        "model": "v4_rnnt",
        "duration": 1.5,
    }
    asyncio.run(s3.save(job))

    loaded = asyncio.run(s3.load(job.id))
    assert loaded is not None and loaded.result is not None
    assert loaded.result["text"] == "привет"


def test_the_state_of_a_job_is_written_twice(s3: S3Store) -> None:
    """A transition rewrites the state: the body of a save is a fresh reader every time."""
    job = a_job()
    asyncio.run(s3.save(job))
    job.state = "running"
    asyncio.run(s3.save(job))

    loaded = asyncio.run(s3.load(job.id))
    assert loaded is not None and loaded.state == "running"
