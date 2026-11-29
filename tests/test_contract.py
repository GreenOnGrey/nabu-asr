"""The HTTP contract of FTR.NAB.MEM-0003 tech §2 with a fake engine (qa MET-ASR-02, MET-ASR-03)."""

from __future__ import annotations

import logging

from fastapi.testclient import TestClient

import audio
from app import create_app
from tests.fake_engine import FakeEngine, copy_decoder


def test_transcript_shape(client: TestClient, voice: tuple[str, bytes, str]) -> None:
    """200 is `{text, segments, language, engine, model, duration}`; a segment is `{start,
    end, text}`."""
    response = client.post("/asr", files={"audio_file": voice})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"text", "segments", "language", "engine", "model", "duration"}
    # FTR.NAB.MEM-0003 tech §2: the length of the recording, the end of its last segment.
    assert body["duration"] == body["segments"][-1]["end"]
    assert body["text"] == "проверка распознавания речи"
    assert body["engine"] == "fake"
    assert body["model"] == "fake-1"
    assert body["language"] == "ru"
    assert body["segments"]
    for segment in body["segments"]:
        assert set(segment) == {"start", "end", "text"}
        assert isinstance(segment["start"], float)
        assert isinstance(segment["end"], float)
        assert segment["start"] <= segment["end"]


def test_upload_reaches_the_engine(
    client: TestClient, engine: FakeEngine, voice: tuple[str, bytes, str]
) -> None:
    """The multipart file is decoded to a WAV of the request and handed to the engine."""
    client.post("/asr", files={"audio_file": voice})

    assert len(engine.calls) == 1
    assert engine.calls[0].bytes == len(voice[1])


def test_default_language_is_auto(
    client: TestClient, engine: FakeEngine, voice: tuple[str, bytes, str]
) -> None:
    """Without `language` the engine detects one and the answer names it (R20, tech §2)."""
    response = client.post("/asr", files={"audio_file": voice})

    assert response.status_code == 200
    assert engine.calls[0].language is None
    assert response.json()["language"] == "ru"


def test_language_hint_reaches_the_engine(
    client: TestClient, engine: FakeEngine, voice: tuple[str, bytes, str]
) -> None:
    response = client.post("/asr?language=en", files={"audio_file": voice})

    assert response.status_code == 200
    assert engine.calls[0].language == "en"
    assert response.json()["language"] == "en"


def test_unsupported_language_is_422(
    client: TestClient, engine: FakeEngine, voice: tuple[str, bytes, str]
) -> None:
    """A language of the interface the engine does not serve: 422 `language_unsupported`."""
    response = client.post("/asr?language=de", files={"audio_file": voice})

    assert response.status_code == 422
    assert response.json()["code"] == "language_unsupported"
    assert "de" in response.json()["message"]
    assert engine.calls == []


def test_unknown_language_code_is_422(client: TestClient, voice: tuple[str, bytes, str]) -> None:
    response = client.post("/asr?language=kk", files={"audio_file": voice})

    assert response.status_code == 422
    assert response.json()["code"] == "language_unsupported"


def test_vad_filter_reaches_the_engine(
    client: TestClient, engine: FakeEngine, voice: tuple[str, bytes, str]
) -> None:
    client.post("/asr", files={"audio_file": voice})
    client.post("/asr?vad_filter=false", files={"audio_file": voice})

    assert [call.vad_filter for call in engine.calls] == [True, False]


def test_missing_audio_file_is_422(client: TestClient) -> None:
    response = client.post("/asr")

    assert response.status_code == 422


def test_output_other_than_json_is_422(client: TestClient, voice: tuple[str, bytes, str]) -> None:
    response = client.post("/asr?output=text", files={"audio_file": voice})

    assert response.status_code == 422


def test_empty_upload_is_audio_invalid(client: TestClient) -> None:
    response = client.post("/asr", files={"audio_file": ("voice.wav", b"", "audio/wav")})

    assert response.status_code == 422
    assert response.json()["code"] == "audio_invalid"


def test_undecodable_upload_is_audio_invalid(voice: tuple[str, bytes, str]) -> None:
    def decoder(_: object, __: object) -> None:
        raise audio.AudioError("ffmpeg failed with code 1")

    with TestClient(create_app(engine=FakeEngine(), decoder=decoder)) as client:
        response = client.post("/asr", files={"audio_file": voice})

    assert response.status_code == 422
    assert response.json()["code"] == "audio_invalid"


def test_engine_failure_is_500_without_text(voice: tuple[str, bytes, str]) -> None:
    engine = FakeEngine()
    engine.failure = RuntimeError("decoder exploded")
    with TestClient(create_app(engine=engine, decoder=copy_decoder)) as client:
        response = client.post("/asr", files={"audio_file": voice})

    assert response.status_code == 500
    body = response.json()
    assert body["code"] == "recognition_failed"
    assert engine.text not in body["message"]


def test_healthz_names_the_loaded_engine(client: TestClient) -> None:
    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"ok": True, "engine": "fake", "model": "fake-1", "stream": None}


def test_healthz_without_weights_is_503(monkeypatch) -> None:
    """The image carries no weights: the process answers, the probes see it is not ready."""
    from app import slot as slot_module

    def fail(_: object) -> None:
        raise RuntimeError("the model and its weights are not on the volume")

    monkeypatch.setattr(slot_module, "build_engine", fail)
    with TestClient(create_app()) as client:
        assert client.get("/healthz").status_code == 503
        assert client.get("/healthz").json() == {
            "ok": False,
            "engine": "whisper",
            "model": "small",
            "stream": None,
        }
        response = client.post("/asr", files={"audio_file": ("voice.wav", b"RIFF", "audio/wav")})

    assert response.status_code == 500
    assert response.json()["code"] == "engine_unavailable"


def test_models_lists_both_engines(client: TestClient) -> None:
    body = client.get("/models").json()

    engines = {item["engine"]: item["models"] for item in body["engines"]}
    assert set(engines) == {"whisper", "gigaam"}
    assert "large-v3-turbo" in engines["whisper"]
    assert "small" in engines["whisper"]
    assert "distil-large-v3" in engines["whisper"]
    assert engines["gigaam"] == [
        "v1_ctc",
        "v1_rnnt",
        "v2_ctc",
        "v2_rnnt",
        "v3_ctc",
        "v3_rnnt",
        "v3_e2e_ctc",
        "v3_e2e_rnnt",
        "v4_ctc",
        "v4_rnnt",
    ]


def test_no_transcript_in_the_log(
    client: TestClient, engine: FakeEngine, voice: tuple[str, bytes, str], caplog
) -> None:
    """The service logs the request, never the audio and never the text (AGENTS.md rules)."""
    caplog.set_level(logging.DEBUG)

    client.post("/asr", files={"audio_file": voice})

    assert engine.text not in caplog.text


def test_metrics_expose_lane_engine_and_requests(
    client: TestClient, voice: tuple[str, bytes, str]
) -> None:
    """FTR.NAB.MEM-0003 R9: /metrics carries the lane, the library and the result of a request."""
    assert client.post("/asr", files={"audio_file": voice}).status_code == 200
    response = client.get("/metrics")

    assert response.status_code == 200
    assert 'nabu_speech_info{engine="fake",lane="live",model="fake-1"} 1.0' in response.text
    assert 'nabu_speech_requests_total{lane="live",result="ok"}' in response.text
    assert 'nabu_speech_queue_depth{lane="live"}' in response.text
    assert 'nabu_speech_processing_seconds_count{lane="live"}' in response.text
