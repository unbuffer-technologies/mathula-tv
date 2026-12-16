"""The ceiling holds the SENTENCE at the pace, not the generation it is spoken in (job 379b79a7 u2, 2026-12-10): a generation carries the lead sentence in front of it and a follow word after it, and a short slow
lead pulled the mean of the whole to 5.8 while the sentence itself ran at 7.5 syllables a second."""
from __future__ import annotations

import numpy as np

from mathula_tv import omnivoice_cache as oc
from mathula_tv import omnivoice_duration as od
from mathula_tv import speech_density as sd
from mathula_tv.omnivoice_tts import OmniVoiceClient, syllables

RATE = 24000
LEAD = "Cha ngiyabonga kakhulu bomma."
SENT = "ngiyabonga kakhulu bomma nobaba namhlanje ngoba sisebenze kanzima."
FOLLOW = "Futhi"
FULL = f"{LEAD} {SENT} {FOLLOW}"
LEAD_S, SENT_S, FOLLOW_S = 3.5, 24 / 7.0, 0.4          # the voice says the lead slowly and the sentence at 7 syllables a second


def _timeline(scale: float) -> list[dict]:
    words, at = [], 0.0
    for chunk, seconds in ((LEAD, LEAD_S), (SENT, SENT_S), (FOLLOW, FOLLOW_S)):
        tokens = chunk.split()
        step = seconds * scale / len(tokens)
        for _ in tokens:
            words.append({"start_s": at, "end_s": at + step * 0.9})
            at += step
    return words


class _Client(OmniVoiceClient):
    def __init__(self) -> None:
        super().__init__("http://x")
        self.asked = []
        self.pace_parts[FULL] = (LEAD, FOLLOW)

    def _synthesize_plain(self, **ask):
        self.asked.append(ask.get("durations_s"))
        pin = (ask.get("durations_s") or [None])[0]
        natural = LEAD_S + SENT_S + FOLLOW_S
        seconds = natural + od.EDGE_PAD_S if pin is None else pin
        audio = (np.ones(int(seconds * RATE)) * 1000).astype(np.int16)
        return oc.assemble([audio], RATE, [], [_timeline((seconds - od.EDGE_PAD_S) / natural)], 0.5)


def _sentence_pace(reply: dict) -> float:
    words = [{"text": tok, **w} for tok, w in zip(FULL.split(), reply["words"][0])]
    rows = sd.sentence_rates(words[len(LEAD.split()):len(words) - 1])
    return rows[0]["syllables_per_s"]


def test_the_generation_mean_is_under_the_ceiling_but_the_sentence_is_not():
    # the situation the fix is for: the mean over lead + sentence + follow is below 5.8, the sentence is above it
    total = syllables(FULL)
    assert total / (LEAD_S + SENT_S + FOLLOW_S) < 5.8
    assert syllables(SENT) / SENT_S > 5.8


def test_the_sentence_itself_is_held_to_the_ceiling():
    client = _Client()
    reply = client.synthesize(spans=[FULL], gaps_ms=[], reference=None, align=True)
    assert len(client.asked) >= 2 and client.pace_log and "own_need_s" in client.pace_log[0]
    assert _sentence_pace(reply) <= 5.8 * 1.04


def test_a_sentence_already_under_the_ceiling_is_left_alone():
    client = _Client()
    client.pace_ceiling = 8.0                                       # nothing is above it
    client.synthesize(spans=[FULL], gaps_ms=[], reference=None, align=True)
    assert len(client.asked) == 1


def test_a_generation_with_no_registered_lead_is_judged_as_a_whole_as_before():
    client = _Client()
    client.pace_parts.clear()                                       # no lead, no follow known: the whole text is the sentence, and its mean is under the ceiling
    client.synthesize(spans=[FULL], gaps_ms=[], reference=None, align=True)
    assert len(client.asked) == 1


def test_a_draw_that_overshoots_is_not_kept_over_a_nearer_one():
    scales = iter([2.2, 1.1, 1.25])                                 # the pin's answers: far too long, a little short, right

    class Wild(_Client):
        def _synthesize_plain(self, **ask):
            self.asked.append(ask.get("durations_s"))
            pin = (ask.get("durations_s") or [None])[0]
            natural = LEAD_S + SENT_S + FOLLOW_S
            scale = 1.0 if pin is None else next(scales)
            seconds = natural * scale + od.EDGE_PAD_S
            audio = (np.ones(int(seconds * RATE)) * 1000).astype(np.int16)
            return oc.assemble([audio], RATE, [], [_timeline(scale)], 0.5)

    client = Wild()
    reply = client.synthesize(spans=[FULL], gaps_ms=[], reference=None, align=True)
    pace = _sentence_pace(reply)
    assert pace <= 5.8 and pace >= 24 / (SENT_S * 1.2 * 2.2) and syllables(SENT) / (SENT_S * 2.2) < pace          # not the 2.2x draw (3.2 syllables a second)
