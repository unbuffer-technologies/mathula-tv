"""A stretched or compressed unit's spans are drawn again at that length; nothing else is slowed (the syllable speed limit is retired, 2026-12-24)."""
from __future__ import annotations

import numpy as np

from mathula_tv import omnivoice_cache as oc
from mathula_tv import omnivoice_duration as od
from mathula_tv.omnivoice_tts import OmniVoiceClient

RATE = 24000
TEXT = "ngiyabonga kakhulu bomma nobaba namhlanje ngoba sisebenze kanzima"


def _reply(seconds: float, text: str) -> dict:
    audio = (np.ones(int(seconds * RATE)) * 1000).astype(np.int16)
    return oc.assemble([audio], RATE, [], [[{"w": text}]], 0.5)


class _Client(OmniVoiceClient):
    """Answers a pinned draw with `response` x the pin (the pin does not answer one to one) and an unpinned one with 3 s."""

    def __init__(self, response: float = 1.0) -> None:
        super().__init__("http://x")
        self.response, self.asked = response, []

    def _synthesize_plain(self, **ask):
        self.asked.append(ask.get("durations_s"))
        pin = (ask.get("durations_s") or [None])[0]
        return _reply(3.0 if pin is None else pin * self.response, TEXT)


def _speech(reply) -> float:
    parts, rate = oc.split_reply(reply)
    return len(parts[0]) / rate - od.EDGE_PAD_S


def test_a_dense_span_is_left_as_the_voice_says_it():
    client = _Client()
    client.synthesize(spans=[TEXT], gaps_ms=[], reference=None, align=True)
    assert client.asked == [None]


def test_a_stretch_asks_the_span_to_be_spoken_that_much_longer():
    client = _Client()
    reply = client.synthesize(spans=[TEXT], gaps_ms=[], reference=None, align=True, stretch=1.1)
    plain = 3.0 - od.EDGE_PAD_S
    assert client.asked[1][0] == round(plain * 1.1 + od.EDGE_PAD_S, 3)
    assert abs(_speech(reply) - plain * 1.1) < 0.05


def test_a_compress_asks_for_a_shorter_draw():
    client = _Client()
    reply = client.synthesize(spans=[TEXT], gaps_ms=[], reference=None, align=True, stretch=0.85)
    assert abs(_speech(reply) - (3.0 - od.EDGE_PAD_S) * 0.85) < 0.05


def test_a_pin_that_falls_short_is_corrected_once_and_no_more():
    client = _Client(response=0.8)
    client.synthesize(spans=[TEXT], gaps_ms=[], reference=None, align=True, stretch=1.2)
    assert len(client.asked) == 3                                  # the plain draw, the pin, the corrected pin
    assert client.asked[2][0] > client.asked[1][0]


def test_the_pins_of_several_spans_are_asked_in_one_request_a_round():
    class _Several(_Client):
        def _synthesize_plain(self, **ask):
            self.asked.append(ask.get("durations_s"))
            pins = ask.get("durations_s") or [None] * len(ask["spans"])
            parts = [(np.ones(int((3.0 if pin is None else pin * self.response) * RATE)) * 1000).astype(np.int16) for pin in pins]
            return oc.assemble(parts, RATE, [0] * (len(parts) - 1), [[{"w": TEXT}] for _ in parts], 0.5)

    client = _Several(response=0.8)
    reply = client.synthesize(spans=[TEXT, TEXT, TEXT], gaps_ms=[100, 100], reference=None, align=True, stretch=1.2)
    assert [None if a is None else len(a) for a in client.asked] == [None, 3, 3]          # the plain draw, every pin, every corrected pin
    parts, rate = oc.split_reply(reply)
    assert len(parts) == 3 and all(len(p) / rate - od.EDGE_PAD_S > (3.0 - od.EDGE_PAD_S) * 1.05 for p in parts)


def test_a_span_with_a_duration_of_its_own_and_a_short_span_are_left_alone():
    client = _Client()
    client.synthesize(spans=[TEXT], gaps_ms=[], reference=None, durations_s=[5.0], align=True, stretch=1.1)
    client.synthesize(spans=["ngiyabonga"], gaps_ms=[], reference=None, align=True, stretch=1.1)
    assert client.asked == [[5.0], None]


def test_the_stretch_marker_is_never_spoken_and_counts_as_a_factor():
    from mathula_tv.delivery import strip_pauses, stretch_pct
    from mathula_tv.omnivoice_tts import unit_stretch

    assert strip_pauses("Sawubona bo ~stretch10") == "Sawubona bo"
    assert stretch_pct("a ~stretch40") == 15
    assert abs(unit_stretch({"parts": [{"type": "text", "text": "Sawubona ~stretch10"}]}) - 1.10) < 1e-9


def test_the_compress_marker_is_a_factor_below_one_and_is_never_spoken():
    from mathula_tv.delivery import compress_pct, strip_pauses
    from mathula_tv.omnivoice_tts import unit_stretch

    assert strip_pauses("Sawubona bo ~compress12") == "Sawubona bo"
    assert compress_pct("a ~compress90") == 20
    assert abs(unit_stretch({"parts": [{"type": "text", "text": "Sawubona ~compress10"}]}) - 0.90) < 1e-9
