"""A span the voice speaks faster than the pace ceiling is drawn again with its duration pinned to its syllables at that pace."""
from __future__ import annotations

import numpy as np

from mathula_tv import omnivoice_cache as oc
from mathula_tv import omnivoice_duration as od
from mathula_tv.omnivoice_tts import OmniVoiceClient, syllables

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


def test_a_fast_span_is_drawn_again_at_its_syllables_over_the_ceiling():
    client = _Client()
    syl = syllables(TEXT)
    reply = client.synthesize(spans=[TEXT], gaps_ms=[], reference=None, align=True)
    parts, rate = oc.split_reply(reply)
    assert syl / 3.0 > 5.8                                        # the plain draw is too fast for the test to mean anything otherwise
    assert abs(len(parts[0]) / rate - od.EDGE_PAD_S - syl / 5.8) < 0.05
    assert client.pace_log and client.pace_log[0]["target_s"] == round(syl / 5.8, 2)


def test_a_pin_that_falls_short_is_corrected_once_and_no_more():
    client = _Client(response=0.8)
    client.synthesize(spans=[TEXT], gaps_ms=[], reference=None, align=True)
    assert len(client.asked) == 3                                  # the plain draw, the pin, the corrected pin
    assert client.asked[2][0] > client.asked[1][0]


def test_a_span_with_a_duration_of_its_own_and_a_short_span_are_left_alone():
    client = _Client()
    client.synthesize(spans=[TEXT], gaps_ms=[], reference=None, durations_s=[5.0], align=True)
    client.synthesize(spans=["ngiyabonga"], gaps_ms=[], reference=None, align=True)
    assert client.asked == [[5.0], None]


def test_the_ceiling_can_be_switched_off():
    client = _Client()
    client.pace_ceiling = 0
    client.synthesize(spans=[TEXT], gaps_ms=[], reference=None, align=True)
    assert len(client.asked) == 1


def test_a_stretch_asks_a_span_under_the_ceiling_to_be_spoken_longer():
    client = _Client()
    long_text = TEXT + " " + TEXT                               # 42 syllables
    client._synthesize_plain = lambda **ask: (client.asked.append(ask.get("durations_s")) or _reply(8.0 if not ask.get("durations_s") else ask["durations_s"][0], long_text))
    reply = client.synthesize(spans=[long_text], gaps_ms=[], reference=None, align=True, stretch=1.1)
    parts, rate = oc.split_reply(reply)
    assert syllables(long_text) / 7.8 < 5.8                    # the plain draw (7.8 s of speech) is under the ceiling
    assert client.asked[1][0] > 8.0 * 1.09                     # pinned to about 10% longer
    assert len(parts[0]) / rate > 8.0 * 1.08


def test_the_stretch_marker_is_never_spoken_and_counts_as_a_factor():
    from mathula_tv.delivery import strip_pauses, stretch_pct
    from mathula_tv.omnivoice_tts import unit_stretch

    assert strip_pauses("Sawubona bo ~stretch10") == "Sawubona bo"
    assert stretch_pct("a ~stretch40") == 15
    assert abs(unit_stretch({"parts": [{"type": "text", "text": "Sawubona ~stretch10"}]}) - 1.10) < 1e-9


def test_a_compress_asks_a_sluggish_span_for_a_shorter_draw_and_never_past_the_ceiling():
    client = _Client()
    long_text = TEXT + " " + TEXT                               # 42 syllables
    client._synthesize_plain = lambda **ask: (client.asked.append(ask.get("durations_s")) or _reply(10.0 if not ask.get("durations_s") else ask["durations_s"][0], long_text))
    reply = client.synthesize(spans=[long_text], gaps_ms=[], reference=None, align=True, stretch=0.85)       # 9.8 s of speech = 4.3 syl/s; 15% shorter = 8.3 s = 5.1 syl/s
    parts, rate = oc.split_reply(reply)
    assert abs(len(parts[0]) / rate - od.EDGE_PAD_S - 9.8 * 0.85) < 0.1
    reply = client.synthesize(spans=[long_text], gaps_ms=[], reference=None, align=True, stretch=0.5)        # a half would be 8.6 syl/s: held at the ceiling
    parts, rate = oc.split_reply(reply)
    assert abs(len(parts[0]) / rate - od.EDGE_PAD_S - syllables(long_text) / 5.8) < 0.1


def test_the_compress_marker_is_a_factor_below_one_and_is_never_spoken():
    from mathula_tv.delivery import compress_pct, strip_pauses
    from mathula_tv.omnivoice_tts import unit_stretch

    assert strip_pauses("Sawubona bo ~compress12") == "Sawubona bo"
    assert compress_pct("a ~compress90") == 20
    assert abs(unit_stretch({"parts": [{"type": "text", "text": "Sawubona ~compress10"}]}) - 0.90) < 1e-9
