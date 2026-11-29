"""Jobs of the batch lane (FTR.NAB.MEM-0003 tech §2, qa MET-JOB-01…07).

The store is a dictionary: no S3 and no weights in the contract tests. The runner takes one job at a
time in the background, so the tests wait for the state of a job instead of sleeping a fixed time.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import create_app
from app.jobs import MemoryStore
from config import Settings
from tests.fake_engine import FakeEngine, copy_decoder

VOICE = ("voice.wav", b"RIFF" + b"\x00" * 60, "audio/wav")


def make(store: MemoryStore, engine: FakeEngine | None = None, **env: str) -> TestClient:
    settings = Settings.from_env({"ASR_LANE": "batch", **env})
    return TestClient(
        create_app(
            engine=engine or FakeEngine(),
            settings=settings,
            decoder=copy_decoder,
            store=store,
        )
    )


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore()


@pytest.fixture
def jobs(store: MemoryStore) -> Iterator[TestClient]:
    with make(store) as client:
        yield client


def wait_for(client: TestClient, job_id: str, state: str = "done", seconds: float = 10.0) -> dict:
    """Poll the job as the worker of nabu-core does, and answer its last body."""
    deadline = time.monotonic() + seconds
    body: dict = {}
    while time.monotonic() < deadline:
        body = client.get(f"/jobs/{job_id}").json()
        if body["state"] == state:
            return body
        time.sleep(0.02)
    raise AssertionError(f"the job stayed {body.get('state')!r}, want {state!r}")


# MET-JOB-01: a submission answers 202 with the job, and the job ends done with the transcript.
def test_a_submitted_job_ends_with_the_transcript(jobs: TestClient) -> None:
    response = jobs.post("/jobs", files={"audio_file": VOICE})

    assert response.status_code == 202
    body = response.json()
    assert body["state"] in ("queued", "running", "done")
    assert set(body) <= {
        "id",
        "state",
        "language",
        "submitted_at",
        "started_at",
        "finished_at",
        "result",
        "error",
    }

    done = wait_for(jobs, body["id"])
    assert done["result"]["text"] == "проверка распознавания речи"
    assert done["result"]["engine"] == "fake"
    assert done["result"]["duration"] > 0
    assert done["finished_at"]


# MET-JOB-02: the same idempotency key answers the same job, and the audio is recognised once.
def test_the_same_key_answers_the_same_job(jobs: TestClient, store: MemoryStore) -> None:
    first = jobs.post("/jobs", files={"audio_file": VOICE}, headers={"Idempotency-Key": "m-1/1"})
    second = jobs.post("/jobs", files={"audio_file": VOICE}, headers={"Idempotency-Key": "m-1/1"})

    assert second.status_code == 202
    assert second.json()["id"] == first.json()["id"]
    wait_for(jobs, first.json()["id"])


# MET-JOB-03: a language the engine does not serve is 422 before the audio reaches the store.
def test_unsupported_language_is_422(jobs: TestClient, store: MemoryStore) -> None:
    response = jobs.post("/jobs?language=de", files={"audio_file": VOICE})

    assert response.status_code == 422
    assert response.json()["code"] == "language_unsupported"
    assert store.jobs == {}


# MET-JOB-04: an unknown job is 404 job_unknown — the client of a restarted pod submits again.
def test_unknown_job_is_404(jobs: TestClient) -> None:
    response = jobs.get("/jobs/3f2b8f8b0a0a4a6f9f9a1c1c1c1c1c1c")

    assert response.status_code == 404
    assert response.json()["code"] == "job_unknown"


# MET-JOB-05: a cancelled job keeps no result, and its audio leaves the store.
def test_a_cancelled_job_is_dropped(store: MemoryStore) -> None:
    engine = FakeEngine()
    engine.gate = threading.Event()
    with make(store, engine=engine) as client:
        body = client.post("/jobs", files={"audio_file": VOICE}).json()
        wait_for(client, body["id"], "running")

        assert client.delete(f"/jobs/{body['id']}").status_code == 204
        engine.gate.set()
        time.sleep(0.2)

        # the model finished, and its answer is thrown away: a cancelled meeting is not saved
        assert client.get(f"/jobs/{body['id']}").json()["state"] == "cancelled"
        assert store.audio == {}


# MET-JOB-06: a failed recognition ends failed with a code, never with the text of the error.
def test_a_broken_engine_ends_the_job_failed(store: MemoryStore) -> None:
    engine = FakeEngine()
    engine.failure = RuntimeError("decoder exploded")
    with make(store, engine=engine) as client:
        body = client.post("/jobs", files={"audio_file": VOICE}).json()
        failed = wait_for(client, body["id"], "failed")

    assert failed["error"]["code"] == "recognition_failed"
    assert "decoder exploded" not in failed["error"]["message"]


# MET-JOB-07: the queue of the lane is bounded; a meeting beyond it waits for the next attempt.
def test_a_full_queue_is_429(store: MemoryStore) -> None:
    engine = FakeEngine()
    engine.gate = threading.Event()
    with make(store, engine=engine, ASR_JOBS_MAX="1") as client:
        first = client.post("/jobs", files={"audio_file": VOICE})
        assert first.status_code == 202
        wait_for(client, first.json()["id"], "running")
        second = client.post("/jobs", files={"audio_file": VOICE})
        engine.gate.set()

    assert second.status_code == 429
    assert second.json()["code"] == "queue_full"


# MET-JOB-08: a pod that took a running job falls; the next pod picks the job up and reads it again.
def test_a_job_of_a_dead_pod_is_picked_up(store: MemoryStore) -> None:
    with make(store) as client:
        body = client.post("/jobs", files={"audio_file": VOICE}).json()
        wait_for(client, body["id"])

    job = store.jobs[body["id"]]
    job.state = "running"
    job.finished_at = None
    job.result = None

    with make(store) as client:
        done = wait_for(client, body["id"])

    assert done["result"]["text"] == "проверка распознавания речи"


# MET-JOB-09: a lane without a store serves no jobs and says so instead of accepting the audio.
def test_a_lane_without_store_is_503() -> None:
    settings = Settings.from_env({"ASR_LANE": "live", "S3_ENDPOINT": "", "S3_BUCKET": ""})
    with TestClient(
        create_app(engine=FakeEngine(), settings=settings, decoder=copy_decoder)
    ) as client:
        response = client.post("/jobs", files={"audio_file": VOICE})

    assert response.status_code == 503
    assert response.json()["code"] == "jobs_unavailable"


def test_a_job_is_not_in_the_log(store: MemoryStore, caplog) -> None:
    """The service logs the job, never the audio and never the text (AGENTS.md rules)."""
    with make(store) as client:
        body = client.post("/jobs", files={"audio_file": VOICE}).json()
        wait_for(client, body["id"])

    assert "проверка распознавания речи" not in caplog.text


def test_the_scratch_of_a_dead_pod_is_removed(tmp_path: Path) -> None:
    """The scratch directory holds the audio of one job and nothing of a previous run."""
    leftover = tmp_path / "jobs" / "job-old"
    leftover.mkdir(parents=True)
    (leftover / "audio").write_bytes(b"old")

    settings = Settings.from_env({"ASR_LANE": "batch", "ASR_JOBS_PATH": str(tmp_path / "jobs")})
    with TestClient(
        create_app(
            engine=FakeEngine(), settings=settings, decoder=copy_decoder, store=MemoryStore()
        )
    ):
        assert list((tmp_path / "jobs").iterdir()) == []
