"""The jobs of the lane in S3 (FTR.NAB.MEM-0003 tech §2).

The state of a job and its audio live in the bucket of the stand, under `<prefix>/jobs/<id>/`; the
idempotency keys live under `<prefix>/keys/`. Nothing of a job is kept in the pod, so a job outlives
the pod that took it and a client that comes late still finds its result. The bucket is the one of
nabu-core: the recogniser creates nothing and owns no configuration of its own.

The objects are small (a state is a few kilobytes) but the calls block: every one of them runs in
the threadpool of the service, never on the event loop.
"""

from __future__ import annotations

import io
import json
import logging
import time
from datetime import datetime
from pathlib import Path

from minio import Minio
from minio.error import S3Error
from starlette.concurrency import run_in_threadpool

from config import Settings

from .jobs import ACTIVE, Job, key_of

log = logging.getLogger("nabu_asr")

# A job directory is `<id>/state.json` and `<id>/audio`; listing the prefix answers both.
_STATE = "state.json"


class S3Store:
    """The store of the deployment: one bucket, two prefixes."""

    def __init__(self, settings: Settings, client: Minio | None = None) -> None:
        self.settings = settings
        self.bucket = settings.s3_bucket
        self.prefix = settings.jobs_prefix
        self.client = client or Minio(
            settings.s3_endpoint,
            access_key=settings.s3_access_key,
            secret_key=settings.s3_secret_key,
            secure=settings.s3_secure,
        )

    # --- names ------------------------------------------------------------------------------------

    def _job(self, job_id: str) -> str:
        return f"{self.prefix}/jobs/{job_id}"

    def _state(self, job_id: str) -> str:
        return f"{self._job(job_id)}/{_STATE}"

    def _audio(self, job_id: str) -> str:
        return f"{self._job(job_id)}/audio"

    def _key(self, key: str) -> str:
        return f"{self.prefix}/keys/{key_of(key)}"

    # --- the contract -----------------------------------------------------------------------------

    async def put_audio(self, job: Job, source: Path) -> None:
        await run_in_threadpool(
            self.client.fput_object, self.bucket, self._audio(job.id), str(source)
        )

    async def fetch_audio(self, job: Job, target: Path) -> None:
        await run_in_threadpool(
            self.client.fget_object, self.bucket, self._audio(job.id), str(target)
        )

    async def drop_audio(self, job: Job) -> None:
        await self._quiet("remove_object", self._audio(job.id))

    async def save(self, job: Job) -> None:
        body = json.dumps(job.to_json()).encode()
        await run_in_threadpool(
            self.client.put_object,
            self.bucket,
            self._state(job.id),
            io.BytesIO(body),
            len(body),
            "application/json",
        )

    async def load(self, job_id: str) -> Job | None:
        try:
            response = await run_in_threadpool(
                self.client.get_object, self.bucket, self._state(job_id)
            )
        except S3Error as exc:
            if exc.code in ("NoSuchKey", "NoSuchBucket"):
                return None
            raise
        try:
            body = await run_in_threadpool(response.read)
        finally:
            response.close()
            response.release_conn()
        return Job.from_json(json.loads(body))

    async def delete(self, job_id: str) -> None:
        job = await self.load(job_id)
        if job is not None and job.key:
            await self._quiet("remove_object", self._key(job.key))
        await self._quiet("remove_object", self._audio(job_id))
        await self._quiet("remove_object", self._state(job_id))

    async def active(self) -> list[Job]:
        """The jobs a restart or a crash left: queued and running, in the order they came."""
        jobs = []
        for name in await self._list(self.prefix + "/jobs/"):
            if not name.endswith("/" + _STATE):
                continue
            job_id = name[len(self.prefix + "/jobs/") : -len("/" + _STATE)]
            job = await self.load(job_id)
            if job is not None and job.state in ACTIVE:
                jobs.append(job)
        return sorted(jobs, key=lambda job: job.submitted_at)

    async def bind(self, key: str, job_id: str) -> None:
        body = job_id.encode()
        await run_in_threadpool(
            self.client.put_object,
            self.bucket,
            self._key(key),
            io.BytesIO(body),
            len(body),
            "text/plain",
        )

    async def bound(self, key: str) -> str | None:
        try:
            response = await run_in_threadpool(self.client.get_object, self.bucket, self._key(key))
        except S3Error as exc:
            if exc.code in ("NoSuchKey", "NoSuchBucket"):
                return None
            raise
        try:
            return (await run_in_threadpool(response.read)).decode().strip() or None
        finally:
            response.close()
            response.release_conn()

    async def expire(self, ttl: float) -> int:
        """Forget a result older than the TTL, and the audio a crash left without a state."""
        cutoff = time.time() - ttl
        gone = 0
        for job_id in await self._job_ids():
            job = await self.load(job_id)
            if job is None:
                # an upload that never became a job: the audio of a pod that died in between
                stamp = await self._modified(self._audio(job_id))
                if stamp is not None and stamp.timestamp() < cutoff:
                    await self._quiet("remove_object", self._audio(job_id))
                    gone += 1
                continue
            if job.state in ACTIVE:
                continue
            finished = job.finished_at or job.submitted_at
            if _epoch(finished) < cutoff:
                await self.delete(job_id)
                gone += 1
        return gone

    async def check(self) -> None:
        """The bucket must exist: nabu-core creates it, the recogniser only writes into it."""
        exists = await run_in_threadpool(self.client.bucket_exists, self.bucket)
        if not exists:
            raise RuntimeError(f"the bucket {self.bucket!r} does not exist")

    # --- the calls of the store -------------------------------------------------------------------

    async def _job_ids(self) -> list[str]:
        prefix = self.prefix + "/jobs/"
        return sorted(
            {
                name[len(prefix) :].partition("/")[0]
                for name in await self._list(prefix)
                if len(name) > len(prefix)
            }
        )

    async def _list(self, prefix: str) -> list[str]:
        objects = await run_in_threadpool(
            lambda: list(self.client.list_objects(self.bucket, prefix=prefix, recursive=True))
        )
        return [item.object_name for item in objects]

    async def _modified(self, name: str):
        try:
            stat = await run_in_threadpool(self.client.stat_object, self.bucket, name)
        except S3Error as exc:
            if exc.code in ("NoSuchKey", "NoSuchBucket"):
                return None
            raise
        return stat.last_modified

    async def _quiet(self, method: str, name: str) -> None:
        """A missing object is the goal of a removal, not an error."""
        try:
            await run_in_threadpool(getattr(self.client, method), self.bucket, name)
        except S3Error as exc:
            if exc.code not in ("NoSuchKey", "NoSuchBucket"):
                raise


def _epoch(value: str) -> float:
    return datetime.fromisoformat(value).timestamp()
