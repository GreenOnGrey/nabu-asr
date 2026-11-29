#!/usr/bin/env bash
# Smoke of the built image (AGENTS.md): the container starts without weights, answers the contract,
# runs ffmpeg, is not root and degrades to ok=false instead of crashing when the model is not there.
#
#   bash tests/test.sh ghcr.io/greenongrey/nabu-asr:0.1.0
#
# The model is pointed at a path that does not exist on purpose: the smoke must never download weights
# (the startup probe of the chart waits for them on the volume, FTR.NAB.MEM-0003 tech §2).
set -euo pipefail

image=${1:?usage: tests/test.sh <image>}
name="nabu-asr-smoke-$$"

cleanup() { docker rm -f "$name" >/dev/null 2>&1 || true; }
trap cleanup EXIT

fail() { echo "smoke: $*" >&2; docker logs "$name" 2>&1 | tail -30 >&2 || true; exit 1; }

docker run -d --name "$name" \
  -e ASR_ENGINE=whisper -e ASR_MODEL=/models/absent -e ASR_MODEL_PATH=/models \
  -p 127.0.0.1::8080 "$image" >/dev/null

port=$(docker port "$name" 8080/tcp | head -1 | sed 's/.*://')
base="http://127.0.0.1:$port"

for _ in $(seq 1 120); do
  curl -fsS -o /dev/null "$base/models" 2>/dev/null && break
  sleep 1
done

# GET /models — both engines and their models, whatever is loaded.
models=$(curl -fsS "$base/models") || fail "GET /models does not answer"
grep -q '"whisper"' <<<"$models" || fail "GET /models names no whisper"
grep -q '"gigaam"' <<<"$models" || fail "GET /models names no gigaam"

# GET /healthz — the shape is the contract; without weights the status is 503 and ok is false.
health=$(curl -sS -w '\n%{http_code}' "$base/healthz") || fail "GET /healthz does not answer"
code=${health##*$'\n'}
body=${health%$'\n'*}
[[ $code == 503 ]] || fail "GET /healthz answered $code without weights, expected 503"
grep -q '"ok":false' <<<"$body" || fail "GET /healthz without weights is not ok=false: $body"
grep -q '"engine":"whisper"' <<<"$body" || fail "GET /healthz names no engine: $body"

# POST /asr — the contract is multipart; a request without the file is a validation error.
code=$(curl -sS -o /dev/null -w '%{http_code}' -X POST "$base/asr") || fail "POST /asr does not answer"
[[ $code == 422 ]] || fail "POST /asr without audio_file answered $code, expected 422"

# POST /asr with a file and no model — the code of the contract, never a traceback or the audio.
head -c 1024 /dev/zero >"/tmp/nabu-asr-smoke-$$.bin"
result=$(curl -sS -w '\n%{http_code}' -F "audio_file=@/tmp/nabu-asr-smoke-$$.bin" "$base/asr")
rm -f "/tmp/nabu-asr-smoke-$$.bin"
code=${result##*$'\n'}
body=${result%$'\n'*}
[[ $code == 500 ]] || fail "POST /asr without a model answered $code, expected 500"
grep -q '"engine_unavailable"' <<<"$body" || fail "POST /asr without a model: $body"

# POST /jobs without an address of the store — the lane serves no jobs and says so (tech §2).
head -c 1024 /dev/zero >"/tmp/nabu-asr-smoke-$$.bin"
code=$(curl -sS -o /dev/null -w '%{http_code}' -F "audio_file=@/tmp/nabu-asr-smoke-$$.bin" "$base/jobs") || fail "POST /jobs does not answer"
rm -f "/tmp/nabu-asr-smoke-$$.bin"
[[ $code == 503 ]] || fail "POST /jobs without a store answered $code, expected 503"

# GET /jobs/{id} of a lane without a store is the same, and never a traceback.
code=$(curl -sS -o /dev/null -w '%{http_code}' "$base/jobs/6f1c") || fail "GET /jobs/{id} does not answer"
[[ $code == 503 ]] || fail "GET /jobs/{id} without a store answered $code, expected 503"

# The image is not root and carries ffmpeg; the weights are not in it.
[[ $(docker exec "$name" id -u) == 10001 ]] || fail "the service does not run as uid 10001"
docker exec "$name" ffmpeg -version >/dev/null || fail "ffmpeg is not in the image"
[[ $(docker exec "$name" sh -c 'ls -A /models | wc -l') == 0 ]] || fail "/models has weights in the image"

docker inspect -f '{{.State.Running}}' "$name" | grep -qx true || fail "the container exited"

echo "smoke: ok ($image)"
