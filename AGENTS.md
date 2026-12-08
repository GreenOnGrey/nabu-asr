# AGENTS.md — nabu-asr

Guide for coding agents and developers working in this repository.

## Workspace

Nabu is four repositories checked out side by side, next to Hammurapi:

| Repository | What it is |
| --- | --- |
| `nabu-core` | Go backend: one binary with modes (api, worker, agent, relay, egress, sandbox, migrate, cleaner) |
| `nabu-web` | React SPA |
| `nabu` | Public docs and the reusable deploy workflow |
| `nabu-asr` (this one) | Speech recognition service of the stand: one HTTP contract, Whisper and GigaAM engines, the live and batch lanes |
| `installer` | The stand: charts of all products, `bin/nabu-deploy`, PriorityClasses |
| `hammurapi-specs` | Source of truth: `FTR.NAB.MEM-0003` (meetings), `FTR.NAB.CHAT-0001` R19/R22 (recogniser), `FTR.INFRA.INST-0001` (the stand) |

- Every change implements a specification from `hammurapi-specs/specs/NAB/<GROUP>/FTR.NAB.<GROUP>-NNNN/`.
  Read all five areas (product, design, arch, tech, qa) before coding. Test IDs come from the qa spec.
- Refer to specs in comments as `FTR.NAB.MEM-0003 R3`, `FTR.NAB.CHAT-0001 R19`.
- When the implementation deviates from a spec, write the deviation into the spec (version bump,
  "Принятые решения") in the same piece of work.
- Do not commit, tag or push unless asked: the maintainer reviews and releases by tags.
- English for code, comments, docs, CI, scripts, logs, test names, and the messages the service returns.
  Russian stays in test fixtures that exercise Russian speech and in `hammurapi-specs`.

## What it is

One image `ghcr.io/greenongrey/nabu-asr` serves both lanes of the stand:

- **live** — voice input of the site, Telegram and VK Teams: short recordings, a synchronous request, high priority;
- **batch** — meeting recordings: long files, a background queue in `nabu-core`, low priority.

The engine is chosen by environment: `whisper` (faster-whisper, CTranslate2) or `gigaam`
(GigaAM v4 RNN-T/CTC). The HTTP contract is one for both engines: `POST /asr`, `GET /healthz`,
`GET /models`; `POST /asr` answers
`{ text, segments: [{ start, end, text }], language, engine, model, duration }`. A recording of a
meeting is a job: `POST /jobs` (multipart, `Idempotency-Key`) answers `202` with `{ id, state, … }`,
`GET /jobs/{id}` carries `queued | running | done | failed | cancelled` with the transcript or the
reason, and `DELETE /jobs/{id}` drops it (FTR.NAB.MEM-0003 tech §2).
Live dictation of the site is `WS /asr/stream` (FTR.NAB.CHAT-0007): it runs an engine of its own
(`ASR_STREAM_ENGINE`), because the lane engine may not stream; `gigaam` streams natively and `whisper`
dictates by windows. Voice messages of messengers and meetings stay on `POST /asr`. There is no diarization and no speaker labels in v1: the user fills the person of a
commitment.

Priority is not implemented here: the queue, the lanes and the PriorityClasses live in `nabu-core`
and `installer`. The service keeps nothing of its own: the state of a job of a meeting lives in the
bucket of the stand (S3), never in the pod, and the batch lane stays one replica — two pods would take
the same job.

## Stack and layout

Python 3.12, FastAPI/uvicorn, ffmpeg, faster-whisper (CTranslate2), gigaam (PyTorch/ONNX), pytest, ruff, Docker.

```text
app/                 FastAPI: /asr, /asr/stream, /jobs, /healthz, /models; main.py — routes,
                     stream.py — dictation over a WebSocket, slot.py — the engines of the process,
                     jobs.py — the jobs of a meeting and their queue, store_s3.py — the jobs in S3
engines/             base.py — the one interface; whisper.py, gigaam.py; heavy imports stay inside them
audio.py             ffmpeg decoding of an upload to one 16 kHz mono WAV; the flag of VAD goes to the engine
config.py            ASR_ENGINE, ASR_MODEL, ASR_MODEL_REVISION, ASR_TIMEOUT, ASR_MODEL_PATH,
                     ASR_STREAM_ENGINE, ASR_STREAM_MODEL, ASR_STREAM_CONTEXT_MS,
                     ASR_STREAM_STEP_MS, ASR_STREAM_SESSIONS, ASR_STREAM_MAX_SECONDS,
                     ASR_JOBS_PREFIX, ASR_JOBS_PATH, ASR_JOBS_MAX, ASR_JOBS_MAX_BYTES,
                     ASR_JOBS_TTL, S3_ENDPOINT, S3_USE_SSL, S3_BUCKET, S3_ACCESS_KEY, S3_SECRET_KEY
tests/               contract tests with a fake engine; a marked slow test for a real model
Dockerfile           no model weights baked in; weights go to the cache PVC
pyproject.toml
.github/workflows/checks.yml   ruff, pytest, actionlint, DEPLOY_WORKFLOW_REF, image build and scan
.github/workflows/release.yml  build, sign, trivy, push, the rollout on a tag
deploy/              versions.env (DEPLOY_WORKFLOW_REF, CHART_VERSION) and sync-ref.sh
tests/test.sh        smoke of the built image
```

- The chart lives in `installer/charts/nabu-asr`: two Deployments from the same image, replicas
  (default 1), resources, PriorityClasses `nabu-asr-live` / `nabu-asr-batch`, model-cache PVC.
- `installer` pins the image version in `config/versions.env`; `nabu-core` gets `ASR_URL` and
  `ASR_BATCH_URL` (`WHISPER_URL` stays an alias of `ASR_URL` for one version).

## Commands

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
ruff check . && ruff format --check .
pytest -q                                   # contract, fake engine, no weights, no ffmpeg
ASR_ENGINE=whisper ASR_MODEL=small ASR_MODEL_PATH=/models uvicorn app:app --port 8080
docker build -t nabu-asr:dev .              # both engines, no weights
bash tests/test.sh nabu-asr:dev             # smoke of the image
```

The engines are extras (`.[whisper]`, `.[gigaam]`); the default install has neither, and the contract
tests need neither. A real-model test is marked and skipped by default: CI does not download weights.
`/healthz` answers 200 only when the weights are loaded (the startup probe of the chart waits for them)
and 503 with `ok: false` while they load or when the model cannot be loaded; `POST /asr` then answers
`500 engine_unavailable`.

## Checks before a commit

A change is ready when every job of `.github/workflows/checks.yml` passes locally at the versions the
workflow pins, plus the matching lines below. Install a missing tool outside the repository at the
pinned version. Name any job you could not run in your report, with the reason.

- Python: `ruff check .`, `ruff format --check .`, `pytest -q`.
- `Dockerfile`, `app/**`: `docker build`, `tests/test.sh`, and
  `trivy image --severity CRITICAL,HIGH --ignore-unfixed nabu-asr:dev`; accepted findings, if any, go to
  `.trivyignore.yaml` with a reason and an expiry.
- `.github/**`, `deploy/versions.env`: `actionlint`, `deploy/sync-ref.sh --check`.
  `DEPLOY_WORKFLOW_REF` and `CHART_VERSION` name tags that are already published.
- A change of the HTTP contract updates `hammurapi-specs` and the client in `nabu-core` in the same piece of work.
- Always, after the checks pass: run the `code-review` skill on the diff to be committed. Fix each
  finding, or name it in your report with the reason it stays. Ask the user when you doubt a finding.

## Rules

- **The service keeps nothing of its own.** No audio or recognised text is logged; the recording of a
  request is processed in memory or a temporary file and deleted; errors never carry the text or the
  audio. The one exception is a job of the batch lane: its audio and its transcript wait in the bucket
  of the stand for `ASR_JOBS_TTL` so a client that comes late finds them, and the audio is deleted the
  moment the job ends.
- **The API is engine-neutral.** No Whisper- or GigaAM-specific field leaks into the contract; the
  engine and model are reported as data.
- **Languages.** Whisper supports the interface languages of Nabu; GigaAM v4 supports ru and en only.
  A language the chosen engine cannot serve is `422 language_unsupported`, and `nabu-core` hides the
  microphone for it.
- **No model weights in the image.** They are downloaded to the cache PVC with pinned revisions, so a
  model change is a deploy change, not an image rebuild. The image stays reproducible.
- **The service is internal.** No authentication; the network policy allows only `nabu-core` api and worker.
- **No queue here, no priority here.** The two lanes and the Kubernetes PriorityClasses are deployed by
  `installer`; the meeting queue is in `nabu-core`.
- **No diarization in v1.** Do not add a second model or a speaker-labeling pipeline without a spec change.
- **Images are published once per version.** A tag is immutable; `installer` pins it; the chart values are
  what gets installed.
- **Python is formatted by `ruff format`; YAML and Helm are edited by hand** and checked by `actionlint`
  and `helm template`.
- **The release rolls out like `nabu-web`.** A tag publishes the image and rolls it out to our stand
  with `deploy-component.yml` of `nabu` (`deploy/versions.env` pins its tag and `CHART_VERSION`);
  `AUTO_DEPLOY=false` turns the rollout off. The chart is still released with `installer`, and the
  version PR there is opened by the same workflow.
- **No secrets** in values, logs, images or the service environment: the model downloads need no key;
  anything else is a reason to stop and ask.

## Releases

A tag `vX.Y.Z` runs `release.yml`: ruff and pytest, build, cosign sign, trivy, push
`ghcr.io/greenongrey/nabu-asr:X.Y.Z`, then the rollout to the stand with `deploy-component.yml` of
`nabu` and the PR of the version in `installer` (the GitHub App `VERSIONS_APP_ID`,
`VERSIONS_APP_PRIVATE_KEY`; without it the PR is not opened and the rollout is unaffected). The chart
is released with `installer`; `deploy/versions.env` pins `DEPLOY_WORKFLOW_REF` and `CHART_VERSION` and
changes only through a PR (`deploy/sync-ref.sh`). The model weights are not part of the image.

## Commits and pull requests

Every commit and every pull request is written in English. The subject of a commit starts with the feature id,
for example `FTR.NAB.MEM-0003: hide the chart table button by default`; a change of several features names the
primary one in the subject and the rest in the body.
