# nabu-asr

Speech recognition service of the Nabu stand: one HTTP contract, two engines (Whisper and GigaAM v4),
two lanes (voice — high priority, meeting recordings — background).

- `POST /asr` — multipart `audio_file`, `language` (`auto` by default), `output=json`, `vad_filter=true`;
  answers `{ text, segments: [{ start, end, text }], language, engine, model, duration }`.
- `POST /jobs` — the same multipart `audio_file` and `language`, plus `Idempotency-Key`: answers `202`
  with `{ id, state, language, submitted_at }` as soon as the audio is in the store, and the model
  reads it in the background. `GET /jobs/{id}` answers the same body with `state` —
  `queued`, `running`, `done` (with `result`, the transcript above), `failed` (with `error`) or
  `cancelled` — and `DELETE /jobs/{id}` drops a job: a queued one never starts, a running one loses
  its result. The state and the audio of a job live in S3 (`S3_*`, `ASR_JOBS_*`), not in the pod, so a
  job outlives a restart; a lane without an address of the store answers `503 jobs_unavailable` and
  keeps no jobs. This is the path of the recordings of meetings; `POST /asr` stays the path of the
  voice of a messenger.
- `WS /asr/stream` — live dictation (FTR.NAB.CHAT-0007 R1): binary frames of 16 kHz mono s16le PCM in,
  JSON `{ text, final }` out with the whole text of the utterance; `{"stop": true}` finishes. The
  engine of a dictation is `ASR_STREAM_ENGINE`/`ASR_STREAM_MODEL`: `gigaam` (`v4_rnnt`) streams
  natively, `whisper` has no streaming mode and dictates by windows (the open one is recognised
  again every `ASR_STREAM_STEP_MS`, by default 2 s). An empty `ASR_STREAM_ENGINE` — no dictation: the
  handshake is refused, and the site records the voice as a file.
- `GET /healthz` — `{ ok, engine, model, stream }`; 200 only when the weights are loaded, 503 with
  `ok: false` while they download or when the model cannot be loaded. `stream` names the dictation
  model and its readiness, or is `null` when the deployment serves no dictation.
- `GET /models` — the engines of the image and the models a deployment may choose.
- `GET /metrics` — Prometheus metrics of the lane: requests and results, queue depth and wait, request
  and recognition time, audio seconds, and `nabu_speech_info{lane, engine, model}`.

The engine and the model are chosen by the deployment (`ASR_ENGINE`, `ASR_MODEL`), not by a rebuild.
The image contains no model weights; they are downloaded to the volume at `ASR_MODEL_PATH` on the first
start. The service stores no audio and no text: a recording lives in a temporary directory of its own
request and is deleted with it, and neither the audio nor the transcript reaches the log. The transcript
lives in `nabu-core` only while a meeting is processed, then it is deleted (or kept for 24 hours after a
failure). There is no diarization in v1.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `ASR_LANE` | `live` | `live` (voice) or `batch` (meetings): a metric label and a dashboard filter |
| `ASR_ENGINE` | `whisper` | `whisper` (faster-whisper, CTranslate2) or `gigaam` (GigaAM v4 RNN-T/CTC) |
| `ASR_MODEL` | `small` (whisper), `v4_rnnt` (gigaam) | The model or checkpoint of the engine |
| `ASR_MODEL_REVISION` | empty | The pinned revision of the weights; Whisper takes an Hugging Face revision. GigaAM's checkpoint revision is the commit of the `gigaam` package pinned in `pyproject.toml` |
| `ASR_MODEL_PATH` | `/models` | The volume of the weights — a cache, not a part of the image |
| `ASR_TIMEOUT` | `2h` | The longest recognition of one request (`7200`, `90m`, `1h30m`); a longer one answers `500 timeout` |
| `ASR_STREAM_ENGINE` | empty | The engine of live dictation (`whisper` or `gigaam`); empty — no dictation |
| `ASR_STREAM_MODEL` | `v4_rnnt` | The model of the dictation engine |
| `ASR_STREAM_CONTEXT_MS` | `640` | The look-ahead of a native stream (`gigaam`): `160`, `320` or `640` ms |
| `ASR_STREAM_STEP_MS` | `0` | How often a window of a `whisper` dictation is recognised; 0 — 2000 ms |
| `ASR_STREAM_SESSIONS` | `2` | Dictations one replica serves at once; a further one is refused |
| `ASR_STREAM_MAX_SECONDS` | `300` | The longest dictation; a longer one ends with `timeout` |
| `S3_ENDPOINT`, `S3_BUCKET`, `S3_ACCESS_KEY`, `S3_SECRET_KEY` | empty | The bucket of the stand: the state and the audio of the jobs. No endpoint — the lane serves no jobs |
| `S3_USE_SSL` | `false` | The bucket is reached over HTTPS |
| `ASR_JOBS_PREFIX` | `asr` | The prefix of the jobs: `<prefix>/jobs/<id>/` and the idempotency keys under `<prefix>/keys/` |
| `ASR_JOBS_PATH` | `/tmp/jobs` | The scratch directory of the lane: an upload is spooled here and the audio of a job is downloaded here while the model reads it |
| `ASR_JOBS_MAX` | `16` | Jobs queued or running at once; one beyond it is `429 queue_full` |
| `ASR_JOBS_MAX_BYTES` | `5Gi` | The audio of those jobs together (`5368709120`, `5GB`, `5Gi`) |
| `ASR_JOBS_TTL` | `24h` | How long a finished job keeps its result for a client that comes late |

Languages: Whisper serves the interface languages of Nabu (`ru`, `en`, `de`, `es`, `fr`, `it`, `zh`) and
detects one on `auto`; GigaAM v4 serves `ru` and `en` and takes `ru` on `auto`. A language the chosen
engine cannot serve is `422 language_unsupported`, and `nabu-core` hides the microphone for it.
`vad_filter` reaches Whisper as its Silero VAD; GigaAM's long-form inference always segments the
recording with the VAD of the model, so the flag is accepted and does not change it.

Errors are `{ code, message }`: `language_unsupported` and `audio_invalid` (422), `job_unknown` (404),
`queue_full` (429), `engine_unavailable`, `timeout` and `recognition_failed` (500), `jobs_unavailable`
and `storage_unavailable` (503). A dictation the service cannot serve — no stream engine, a
language of another engine, all sessions busy — is a failed handshake; a failure inside an open stream
is `{ "error": { code, message } }` and a close (`1008`, `1011`). Dictation languages are those of its
engine: `gigaam` — `ru` and `en`, `whisper` — the interface languages.

## Development

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
ruff check . && ruff format --check .
pytest -q                                   # contract, fake engine, no weights, no ffmpeg needed
ASR_ENGINE=whisper ASR_MODEL=small ASR_MODEL_PATH=/models uvicorn app:app --port 8080
```

The engines are extras: `pip install -e '.[whisper]'` or `'.[gigaam]'`. The GigaAM sources of PyPI are
stale (no v4), so the extra pins a commit of its repository — the checkpoint revision is that pin.
The contract tests use a fake engine and a copy decoder; the real models are covered by
`tests/test_real_engine.py`, which is marked `slow` and skipped without `ASR_REAL_MODEL=1` and
`ASR_REAL_AUDIO=<recording>`. CI downloads no weights.

## Image

```sh
docker build -t nabu-asr:dev .              # both engines, no weights
bash tests/test.sh nabu-asr:dev             # smoke of the image: starts without weights
```

`tests/test.sh` starts the image with a model path that does not exist and checks the contract, the
degraded `ok: false`, ffmpeg, the non-root user and an empty `/models`. A tag `vX.Y.Z` builds, signs
and scans the image and pushes `ghcr.io/greenongrey/nabu-asr:X.Y.Z` (`.github/workflows/release.yml`);
the chart and the version pin live in `installer`.

Specifications: `hammurapi-specs/specs/NAB/MEM/FTR.NAB.MEM-0003/` (meetings, lanes, engines) and
`FTR.NAB.CHAT-0001` R19/R22 (voice input on the stand). Development rules: [AGENTS.md](AGENTS.md).

## Layout

```text
app/            FastAPI: /asr, /healthz, /models, /metrics, the slot of the engine
engines/        base.py — the one interface; whisper.py, gigaam.py — the engines
audio.py        ffmpeg: any upload to one 16 kHz mono WAV of the request
config.py       ASR_ENGINE, ASR_MODEL, ASR_MODEL_REVISION, ASR_TIMEOUT, ASR_MODEL_PATH, ASR_LANE
tests/          contract tests with a fake engine; test.sh — the smoke of the image
```
