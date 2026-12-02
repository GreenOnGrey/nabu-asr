# nabu-asr — the speech recognition of the Nabu stand (FTR.NAB.MEM-0003 tech §2, arch A1, A11).
# One image for both lanes and both engines; no model weights inside: they are downloaded on the first
# start to ASR_MODEL_PATH, the volume of weights. The engine is a deploy variable, not a rebuild.

FROM python:3.12-slim-bookworm AS builder

# The extras of the image: whisper (faster-whisper, CTranslate2) and gigaam (PyTorch). An empty value
# builds an image without engines: it starts, answers /healthz with ok=false and /models (tests/test.sh).
ARG ASR_EXTRAS="whisper,gigaam"

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120

WORKDIR /build
# git and a compiler: the gigaam extra is pinned to a commit of its repository, torch builds its wheels
# for the platform at times. Both stay in this stage.
RUN apt-get update \
    && apt-get -y upgrade \
    && apt-get install -y --no-install-recommends git gcc g++ \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml README.md ./
COPY app ./app
COPY engines ./engines
COPY audio.py config.py ./
# The CPU wheels of torch: the lanes are CPU-only (arch §4) and the CUDA build would triple the image.
RUN if [ -n "${ASR_EXTRAS}" ]; then \
        pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[${ASR_EXTRAS}]"; \
    else \
        pip install .; \
    fi
# faster-whisper opens every file with av.open(..., metadata_errors=...), which PyAV 19 removed: a newer
# wheel turns every recognition into a TypeError while /healthz stays green. The build fails here instead
# of shipping an image that cannot recognise.
RUN case ",${ASR_EXTRAS}," in *,whisper,*) python -c "import av; assert int(av.__version__.split('.')[0]) < 19, f'PyAV {av.__version__} removed metadata_errors: faster-whisper needs av<19'" ;; esac
# GigaAM pins onnx==1.19.*, which carries fixable HIGH CVEs. The 1.21 API is compatible and the image
# scan blocks a HIGH with a fix (CVE-2026-27489, CVE-2026-34445); install it after the resolver.
RUN case ",${ASR_EXTRAS}," in *,gigaam,*) pip install --no-deps --upgrade "onnx==1.21.0" ;; esac
# uvicorn answers the WebSocket of live dictation only with a protocol library installed; without it the
# handshake of /asr/stream is a 404 while /healthz stays green (FTR.NAB.CHAT-0007). The build fails here
# instead of shipping an image whose dictation never opens.
RUN python -c "from uvicorn.protocols.websockets.auto import AutoWebSocketsProtocol as A; assert A is not None"


FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ASR_MODEL_PATH=/models \
    HOME=/tmp

# ffmpeg decodes every upload to one 16 kHz mono WAV (audio.py); the image needs nothing else.
# APT_REFRESH comes from the workflow with every build: a cached layer would keep an outdated Debian
# package whose fix is already published, and the scan of the image would block it (zlib1g on 2026-12-02).
ARG APT_REFRESH=0
RUN echo "apt refresh $APT_REFRESH" \
    && apt-get update \
    && apt-get -y upgrade \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --home-dir /app --shell /usr/sbin/nologin asr \
    && mkdir -p /models \
    && chown 10001:0 /models

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY app ./app
COPY engines ./engines
COPY audio.py config.py pyproject.toml ./

ENV PATH="/opt/venv/bin:$PATH"

# Non-root, no shell; the root filesystem of the pod is read-only (chart of installer).
USER 10001
EXPOSE 8080

# The first start downloads the weights; /healthz answers 200 only when the model is loaded, and the
# startup probe of the chart waits for it.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
