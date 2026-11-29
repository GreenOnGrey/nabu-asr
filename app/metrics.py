"""Prometheus metrics of the recogniser (FTR.NAB.MEM-0003 R9).

The service answers /metrics for the scrape job of the stand. The labels separate the two lanes:
live is the voice of the site and messengers, batch is the recordings of meetings. Engine and model
name the library that runs, so a dashboard shows whether a lane runs Whisper or GigaAM and which
checkpoint. A dictation is one request of a lane and one observation of its audio: the sessions open
right now are a gauge of their own.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# The buckets cover a voice answer (seconds) and a meeting (hours): a queue and a recognition alike.
_SECONDS = (0.5, 1, 2, 3, 5, 8, 12, 20, 30, 60, 120, 300, 600, 1800, 3600, 7200)

REQUESTS = Counter(
    "nabu_speech_requests_total",
    "Recognition requests by lane and result.",
    ["lane", "result"],
)
REQUEST_SECONDS = Histogram(
    "nabu_speech_request_seconds",
    "Full recognition request, from the upload to the answer, by lane.",
    ["lane"],
    buckets=_SECONDS,
)
QUEUE_DEPTH = Gauge(
    "nabu_speech_queue_depth",
    "Requests waiting for the model of the lane.",
    ["lane"],
)
QUEUE_SECONDS = Histogram(
    "nabu_speech_queue_seconds",
    "Wait for the model of the lane, from the request to the start of the recognition.",
    ["lane"],
    buckets=_SECONDS,
)
PROCESSING_SECONDS = Histogram(
    "nabu_speech_processing_seconds",
    "Recognition by the model, without the upload and the queue, by lane.",
    ["lane"],
    buckets=_SECONDS,
)
AUDIO_SECONDS = Histogram(
    "nabu_speech_audio_seconds",
    "Length of the recognised recording by lane.",
    ["lane"],
    buckets=_SECONDS,
)
STREAM_SESSIONS = Gauge(
    "nabu_speech_stream_sessions",
    "Dictations open right now on the lane.",
    ["lane"],
)
JOBS = Gauge(
    "nabu_speech_jobs",
    "Jobs of the lane by state: queued and running are the work of the process.",
    ["lane", "state"],
)
JOBS_TOTAL = Counter(
    "nabu_speech_jobs_done_total",
    "Jobs of the lane that reached their end, by result: a meeting each.",
    ["lane", "result"],
)
INFO = Gauge(
    "nabu_speech_info",
    "1 with the engine and the model of the lane: the library a dashboard shows.",
    ["lane", "engine", "model"],
)
