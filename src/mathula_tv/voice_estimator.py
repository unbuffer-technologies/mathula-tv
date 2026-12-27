"""A stand-in for the voice while the script is written: how long each sentence will be spoken, computed from the text (user, 2026-12-24).

OmniVoice fixes a generation's length before it makes a sound (omnivoice_duration: the text's weight at the pace of the reference clip).  Inside that length, as measured on the voice's own saved
generations (job 3f34bfbf, 277 of them; the constants set on half, tested on the other half): the first word starts late, a pause follows a comma or a full stop, and the words share what is left in
proportion to their letters.  A sentence so estimated was 0.12 s from what the voice said (typical miss; the voice itself varies 0.13 s when it says one sentence again), against 0.28 s for the formula
times 0.93.  Against the finished video (version 3, 49 sentences, after allowing for the best take, SHIPPED): 0.18 s typical, 92% within 0.5 s, none over 1 s.  ``reply`` answers as the voice service would, with word times and quiet noise for audio, so measuring, scoring and placing a unit work unchanged.  Nothing made here is ever cached or heard.
"""
from __future__ import annotations

import hashlib
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from . import omnivoice_duration as od

VERSION = "1"
RATE = 24000
LEAD_S = 0.66          # before the first word of a generation (it moves with the reference clip: 0.46-0.72 s measured)
TAIL_S = 0.26
PAUSE_S = {"none": 0.09, "comma": 0.27, "stop": 0.36}          # the silence after a word, by the punctuation on it
SHIPPED = 0.96          # the video keeps the best of three readings, which is tighter than a reading on average (job 3f34bfbf version 3: computed speech ran 4% over it)
WORDS_AT_LEAST = 0.6          # however many pauses a generation has, this share of its room is left to the words


def _letters(token: str) -> list[str]:
    return re.findall(r"[^\W_]", token)


def _kind(token: str) -> str:
    bare = token.rstrip("\"'”’)]")
    return "stop" if bare.endswith((".", "?", "!", "…")) else "comma" if bare.endswith((",", ";", ":")) or bare in {"-", "–", "—"} else "none"


@contextmanager
def real_voice(backend: Any) -> Iterator[None]:
    """For what has to be heard, or read back from the voice's own takes: the voice speaks inside this, whatever the writer's checks do."""
    client = getattr(backend, "client", None)
    was = getattr(client, "estimator", False)
    if was is True:
        client.estimator = False
    try:
        yield
    finally:
        if was is True:
            client.estimator = True


def layout(text: str, total_s: float, lead_s: float = LEAD_S, tail_s: float = TAIL_S) -> list[tuple[float, float] | None]:
    """(start, end) of each whitespace word of ``text`` inside a generation ``total_s`` long; None for a word with no letter in it."""
    tokens = text.split()
    said = [i for i, token in enumerate(tokens) if _letters(token)]
    out: list[tuple[float, float] | None] = [None] * len(tokens)
    if not said:
        return out
    rank = {"none": 0, "comma": 1, "stop": 2}
    pauses = [PAUSE_S[max((_kind(t) for t in tokens[a:b]), key=rank.__getitem__)] for a, b in zip(said, said[1:])]
    lead, tail = min(lead_s, 0.25 * total_s), min(tail_s, 0.10 * total_s)
    open_s = max(total_s - lead - tail, 0.05)
    room = open_s - sum(pauses)
    if room < WORDS_AT_LEAST * open_s:
        scale = (open_s - WORDS_AT_LEAST * open_s) / max(sum(pauses), 1e-9)
        pauses, room = [p * scale for p in pauses], WORDS_AT_LEAST * open_s
    weights = [len(_letters(tokens[i])) for i in said]
    at = lead
    for k, i in enumerate(said):
        length = SHIPPED * room * weights[k] / sum(weights)
        out[i] = (round(at, 3), round(at + length, 3))
        at += length + (SHIPPED * pauses[k] if k < len(pauses) else 0.0)
    return out


def sentence_seconds(texts: Sequence[str], pace: float, speed: float = 1.0) -> list[float]:
    """How long each sentence of a unit is spoken, first word to last.  Each is voiced behind the sentence before it (its own lead where there is none), as the render does."""
    out: list[float] = []
    for i, text in enumerate(texts):
        lead = texts[i - 1] if i else text
        generation = f"{lead} {text}".strip()
        times = layout(generation, od.span_seconds(generation, pace, speed))[len(lead.split()):]
        spoken = [t for t in times if t]
        out.append(round(spoken[-1][1] - spoken[0][0], 3) if spoken else 0.0)
    return out


def _audio(total_s: float, times: Sequence[tuple[float, float] | None], seed: str) -> np.ndarray:
    """Noise where the words are and near-silence elsewhere: what reads the audio for holes and pauses finds them where the voice would have them."""
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16))
    audio = rng.normal(0.0, 60.0, int(round(total_s * RATE)))
    for span in times:
        if span:
            a, z = int(span[0] * RATE), min(int(span[1] * RATE), len(audio))
            audio[a:z] = rng.normal(0.0, 3000.0, max(z - a, 0))
    return np.clip(audio, -32000, 32000).astype(np.int16)


ASKED_LEAD_S, ASKED_TAIL_S = 0.18, 0.24          # a span asked at natural pace keeps this much before and after its words in the finished unit (measured: 0.18 and 0.24 s)
ASKED_SPOKEN = 0.98          # the takes kept run a touch faster than natural (middle 102-104% on job 48246d26)


def asked_total(asked_s: float) -> float | None:
    """The length of the generation to lay out for a span asked at natural pace (natural_pace).  The voice's words, first to last, take the asked length less the fill model's overhead (zulu_pace.ask_s is
    built that way; over 31 voiced sentences: middle error 0.03 s); laying the whole asked length out as this module lays a generation gave the words about half a second a sentence more than the voice does, so the agent wrote too little and units ended
    2.6-3.2 s early (job 48246d26, 2026-12-27).  None when natural pace is off or the model is not there."""
    if (os.environ.get("OMNIVOICE_NATURAL_PACE") or "").strip().lower() not in {"1", "true", "yes", "on"}:
        return None
    from . import zulu_pace as zp

    voice = zp.load(Path("working"))[1]
    if voice is None:
        return None
    return max(asked_s - float(voice["overhead"]), 0.2) * ASKED_SPOKEN / SHIPPED + ASKED_LEAD_S + ASKED_TAIL_S


def reply(*, spans: Sequence[str], gaps_ms: Sequence[int], reference: Any, durations_s: Sequence[float | None] | None = None, speed: float = 1.0, align: bool = False, **_ignored: Any) -> Mapping[str, Any]:
    """What the voice service would answer for these spans, computed (OmniVoiceClient.estimator)."""
    from . import omnivoice_cache as oc

    pace = od.seconds_per_weight(reference.text, reference.seconds)
    pinned = list(durations_s or [])
    parts, words = [], []
    for index, text in enumerate(str(s) for s in spans):
        pin = float(pinned[index]) if index < len(pinned) and pinned[index] else None
        natural = None if pin is None else asked_total(pin)
        total = natural or pin or od.span_seconds(text, pace, speed)          # a pinned duration is the whole output, as the service gives it (generate(duration=...))
        times = layout(text, total) if natural is None else layout(text, total, ASKED_LEAD_S, ASKED_TAIL_S)
        parts.append(_audio(total, times, text))
        entry = []
        for token, span in zip(text.split(), times):
            if span is None:
                entry.append(None)
                continue
            letters = _letters(token)
            step = (span[1] - span[0]) / len(letters)
            entry.append({"start": span[0], "end": span[1], "score": 1.0, "letters": [[c.lower(), round(span[0] + i * step, 3), 1.0] for i, c in enumerate(letters)]})
        words.append(entry)
    return oc.assemble(parts, RATE, [max(0, int(g)) for g in gaps_ms], words if align else None, 0.0)
