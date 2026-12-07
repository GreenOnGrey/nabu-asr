"""The gigaam dictation: the engine answers pieces of a packet, the session answers the utterance.

`GigaAMStreaming.transcribe_partial` returns only the new text of a packet (its `_publish`
answers `text[len(state.published):]`), so the session has to accumulate it. No weights and no
torch: a fake `gigaam` package and a fake `torch` stand in for the heavy imports of the engine,
as the fake engine of the contract tests does (AGENTS.md).

FTR.NAB.CHAT-0007 qa: STR-01.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator

import pytest

from engines.gigaam import _GigaamStream

FRAME = b"\x00\x01" * 160  # 0.01 s of 16 kHz mono s16le


class _Wave:
    """Enough of a torch tensor for the conversion of a frame: the fake stream ignores it."""

    def to(self, dtype: object) -> _Wave:
        return self

    def __truediv__(self, other: float) -> _Wave:
        return self


def _torch() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        int16="int16",
        float32="float32",
        frombuffer=lambda data, dtype=None: _Wave(),
        empty=lambda size, dtype=None: _Wave(),
    )


class _Result:
    """A `TranscriptionResult` of the package: the text, at least."""

    def __init__(self, text: str) -> None:
        self.text = text


class _Streaming:
    """`GigaAMStreaming` as the package keeps it: the published text and the delta of the packet."""

    def __init__(self, packets: list[str], dual: bool = True) -> None:
        self.sample_rate = 16000
        self._samples = 0
        self._packets = packets
        self._dual = dual
        self._published = ""
        self._finished = False

    def transcribe_partial(self, wave: _Wave, final: bool = False) -> object:
        if self._finished:
            return self._answer("")
        self._finished = final
        self._samples += 1600
        # The engine publishes the whole text so far and answers only its new tail.
        text = self._packets.pop(0) if self._packets else self._published
        delta = text[len(self._published) :]
        self._published = text
        return self._answer(delta)

    def _answer(self, text: str) -> object:
        # v4 is dual-head: the end-to-end head is the text; an older checkpoint has one head.
        if self._dual:
            return {"e2e": _Result(text), "raw": _Result(text)}
        return _Result(text)


@pytest.fixture
def streamed(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[list[str], _Streaming, _GigaamStream]]:
    """The texts the engine publishes, the fake stream and the session over it."""
    packets: list[str] = []
    streaming = _Streaming(packets)
    fake = types.SimpleNamespace(
        GigaAMStreaming=lambda model, context_ms, language=None: streaming,
    )
    monkeypatch.setitem(sys.modules, "gigaam", fake)
    monkeypatch.setitem(sys.modules, "torch", _torch())
    yield packets, streaming, _GigaamStream(object(), "ru", 640, "v4_rnnt")


# STR-01: every packet answers the utterance so far, not the piece the engine just recognized
def test_each_packet_answers_the_utterance_so_far(
    streamed: tuple[list[str], _Streaming, _GigaamStream],
) -> None:
    packets, _, session = streamed
    packets += ["при", "привет", "привет мир"]
    assert session.feed(FRAME) == "при"
    assert session.feed(FRAME) == "привет"
    assert session.feed(FRAME) == "привет мир"


# STR-01: a delta that continues a word must not be separated, and one that starts a word must not
# lose its space: the answers are appended as they are and stripped only for display
def test_word_pieces_and_spaces_are_joined_exactly(
    streamed: tuple[list[str], _Streaming, _GigaamStream],
) -> None:
    packets, _, session = streamed
    packets += ["при", "привет", "привет ", "привет мир", "привет мир!"]
    assert session.feed(FRAME) == "при"
    assert session.feed(FRAME) == "привет"
    assert session.feed(FRAME) == "привет"
    assert session.feed(FRAME) == "привет мир"
    assert session.feed(FRAME) == "привет мир!"


# STR-01: finish answers the utterance plus the last packet; a second finish changes nothing
def test_finish_answers_the_whole_utterance_and_is_idempotent(
    streamed: tuple[list[str], _Streaming, _GigaamStream],
) -> None:
    packets, _, session = streamed
    packets += ["привет", "привет мир"]
    assert session.feed(FRAME) == "привет"
    assert session.finish() == "привет мир"
    assert session.finish() == "привет мир"


# STR-01: the final packet of the package is not rstripped of the replacement character of an
# unfinished symbol; the shown text drops it
def test_the_final_packet_drops_an_unfinished_symbol(
    streamed: tuple[list[str], _Streaming, _GigaamStream],
) -> None:
    packets, _, session = streamed
    packets += ["привет", "привет\ufffd"]
    assert session.feed(FRAME) == "привет"
    assert session.finish() == "привет"


# STR-01: an older checkpoint answers the head itself, not a dict of heads
def test_a_single_head_checkpoint_answers_the_same_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packets = ["при", "привет"]
    streaming = _Streaming(packets, dual=False)
    fake = types.SimpleNamespace(
        GigaAMStreaming=lambda model, context_ms, language=None: streaming,
    )
    monkeypatch.setitem(sys.modules, "gigaam", fake)
    monkeypatch.setitem(sys.modules, "torch", _torch())
    session = _GigaamStream(object(), "ru", 640, "v3_rnnt")
    assert session.feed(FRAME) == "при"
    assert session.feed(FRAME) == "привет"
