"""The level a voice speaks at, and one common level for all the units of a dub.

OmniVoice speaks at the level of its reference clip: a speaker recorded quietly (a phone line, a far microphone) is dubbed quietly, a reporter close to the microphone loudly (job 426b4104: the
dismissed official at -22 dB of speech level, the reporters at -16 to -18 dB, so the person the story is about sounded 6 dB lower than the people questioning him; job 62a71898: the president
quieter than the reporters).  Mastering is a listener's expectation, not a voice's property: every unit is brought to one speech level.

The level is measured on the frames that carry speech (those within 20 dB of the unit's loudest 50 ms), not on the whole unit, so a unit with long pauses is not heard as quieter than one without.
A unit's gain is limited, so a unit with almost no speech in it (one syllable, a breath) is not raised into noise.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

FRAME_S = 0.05
SPEECH_BELOW_LOUDEST_DB = 20.0       # frames louder than this far under the loudest frame are speech; the rest is pause and room
MAX_GAIN_DB = 12.0                   # a unit is raised or lowered by at most this
MIN_SPEECH_S = 0.25                  # a unit with less speech than this has no level of its own: it keeps its gain (0 dB)


def speech_db(audio: np.ndarray, rate: int) -> tuple[float, float] | None:
    """(the level of the speech frames in dB RMS, seconds of speech), or None when there is no speech to measure."""
    audio = np.asarray(audio, dtype=np.float64)
    window = max(1, int(FRAME_S * rate))
    n = len(audio) // window
    if n < 1:
        return None
    frames = np.sqrt(np.mean(audio[: n * window].reshape(n, window) ** 2, axis=1))
    loudest = float(frames.max())
    if loudest <= 1e-6:
        return None
    speech = frames[frames > loudest * 10 ** (-SPEECH_BELOW_LOUDEST_DB / 20.0)]
    if len(speech) * FRAME_S < MIN_SPEECH_S:
        return None
    return float(20 * np.log10(np.sqrt(np.mean(speech ** 2)) + 1e-12)), len(speech) * FRAME_S


def common_level(levels: Sequence[tuple[float, float] | None]) -> float | None:
    """The one level the units are brought to: the mean of their speech levels weighted by the seconds of speech (so the dub's overall loudness stays where it was)."""
    have = [x for x in levels if x]
    if not have:
        return None
    return sum(db * seconds for db, seconds in have) / sum(seconds for _, seconds in have)


def gain_for(level: tuple[float, float] | None, target: float | None) -> float:
    """The linear gain that brings a unit with ``level`` to ``target``, within MAX_GAIN_DB; 1.0 for a unit with no level of its own."""
    if level is None or target is None:
        return 1.0
    return float(10 ** (max(-MAX_GAIN_DB, min(MAX_GAIN_DB, target - level[0])) / 20.0))


def match(pieces: Sequence[np.ndarray], rate: int) -> list[np.ndarray]:
    """The units' audio, each brought to the common speech level."""
    levels = [speech_db(p, rate) for p in pieces]
    target = common_level(levels)
    return [(np.asarray(p, dtype=np.float32) * np.float32(gain_for(lv, target))).astype(np.float32) for p, lv in zip(pieces, levels)]


# -- phrase leveling: no step in loudness at a pause ---------------------------------------------------------------------------------------------------------------------------------

PHRASE_FRAME_S = 0.01
PHRASE_QUIET_DB = 25.0          # a frame this far under the speech level around it is quiet (the same reading as cut_audit's)
PHRASE_PAUSE_S = 0.10           # quiet at least this long is a pause: the speech between two pauses is a phrase
PHRASE_EDGE_S = 1.0             # the speech either side of a pause is compared over this long (cut_audit's reading of a step)
PHRASE_MIN_SPEECH_S = 0.25      # a phrase with less speech than this has no level of its own
PHRASE_NATURAL_DB = 1.5         # a step this small is how speech is; only what is beyond it is a fault
PHRASE_HOLD = 0.15              # how strongly a phrase is held to its own level against closing the steps beside it (0 = only the steps matter)
PHRASE_MAX_GAIN_DB = 8.0
PHRASE_QUIET_TRIGGER_DB = 4.0   # a phrase this far under the dub's usual speech level is a quiet stretch, not a natural dip
PHRASE_QUIET_WEIGHT = 4.0       # how strongly that is asked for against the steps and the hold beside it
PHRASE_QUIET_TOLERANCE_DB = 2.0 # and is raised to within this of the usual level (never above it)
PHRASE_RAMP_S = 0.05            # the gain changes inside the pause, over at most this long (centred in it)
_LEVEL_BLOCK = 100              # the speech level around a frame is taken per second, over a few seconds either side
_LEVEL_REACH = 300


def _frames_db(audio: np.ndarray, rate: int) -> np.ndarray:
    frame = max(1, int(PHRASE_FRAME_S * rate))
    count = len(audio) // frame
    if count == 0:
        return np.zeros(0)
    return 20.0 * np.log10(np.sqrt((audio[: count * frame].reshape(count, frame) ** 2).mean(axis=1)) + 1e-9)


def _local_speech_level(db: np.ndarray) -> np.ndarray:
    level = np.empty(len(db))
    for start in range(0, len(db), _LEVEL_BLOCK):
        level[start: start + _LEVEL_BLOCK] = np.percentile(db[max(0, start - _LEVEL_REACH): start + _LEVEL_BLOCK + _LEVEL_REACH], 95)
    return level


def level_phrases(audio: np.ndarray, rate: int) -> tuple[np.ndarray, list[dict[str, float]]]:
    """The dub with a gain for every phrase (the speech between two pauses) chosen so that no pause has a step in loudness across it.

    The units are already at one level (``match``), but a unit holds sentences made one at a time, and across a pause the speech can be 7-10 dB louder or quieter than the speech before it (cut_audit's
    ``level_step``), which the ear takes for a different microphone.  The step at a pause is read as cut_audit reads it (the speech frames of the PHRASE_EDGE_S either side).  The phrase gains are the least-squares
    answer to "close every step beyond PHRASE_NATURAL_DB, and stay near the phrase's own level (PHRASE_HOLD)", limited to PHRASE_MAX_GAIN_DB; the gain changes only inside a pause (over at most PHRASE_RAMP_S), never
    inside speech.  Returns (the audio, [{start_s, end_s, gain_db}] of the phrases that were changed)."""
    audio = np.asarray(audio, dtype=np.float32)
    db = _frames_db(audio, rate)
    if len(db) < 50:
        return audio, []
    quiet = db < _local_speech_level(db) - PHRASE_QUIET_DB
    edges = np.diff(np.concatenate(([0], quiet.astype(np.int8), [0])))
    pauses = [(int(a), int(b)) for a, b in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]) if (b - a) * PHRASE_FRAME_S >= PHRASE_PAUSE_S or a == 0 or b == len(db)]
    bounds, at = [], 0                                                         # phrases: from the end of one pause to the start of the next
    for a, b in pauses:
        if a > at:
            bounds.append((at, a))
        at = b
    if at < len(db):
        bounds.append((at, len(db)))
    edge = int(PHRASE_EDGE_S / PHRASE_FRAME_S)
    phrases = []
    for a, b in bounds:
        speech = ~quiet[a:b]
        if speech.sum() * PHRASE_FRAME_S < PHRASE_MIN_SPEECH_S:
            continue
        head, tail = db[a: min(b, a + edge)][speech[:edge]], db[max(a, b - edge): b][speech[max(0, b - a - edge):]]
        phrases.append({"a": a, "b": b, "head": float(head.mean()) if len(head) >= 20 else None, "tail": float(tail.mean()) if len(tail) >= 20 else None})
    count = len(phrases)
    if count < 2:
        return audio, []
    rows, target, weight = [], [], []
    for k in range(count - 1):                                                 # the step at the pause between phrase k and k+1
        left, right = phrases[k]["tail"], phrases[k + 1]["head"]
        if left is None or right is None or phrases[k + 1]["a"] - phrases[k]["b"] < 0:
            continue
        step = right - left
        beyond = max(0.0, abs(step) - PHRASE_NATURAL_DB)                       # a natural step is kept as it is: the two phrases are tied to one gain
        row = np.zeros(count)
        row[k], row[k + 1] = -1.0, 1.0                                         # g[k+1] - g[k] = -step: the gains that cancel it
        rows.append(row), target.append(-np.sign(step) * beyond), weight.append(1.0)
    levels = []                                                                # each phrase's own speech level; a phrase far under the dub's usual level is raised toward it (job 4eb19c34: the last 7 s at -28/-34 dB against -21)
    for p in phrases:
        seg = db[p["a"]: p["b"]]
        seg = seg[seg > seg.max() - SPEECH_BELOW_LOUDEST_DB]
        levels.append(float(seg.mean()))
    seconds = np.array([max(0.0, (p["b"] - p["a"]) * PHRASE_FRAME_S) for p in phrases])
    usual = float(np.average(levels, weights=seconds)) if seconds.sum() > 0 else 0.0
    wanted = [max(0.0, usual - lv - PHRASE_QUIET_TOLERANCE_DB) if usual - lv > PHRASE_QUIET_TRIGGER_DB else 0.0 for lv in levels]
    if not any(t for t in target) and not any(wanted):
        return audio, []
    for k in range(count):
        row = np.zeros(count)
        row[k] = 1.0
        if wanted[k]:
            rows.append(row.copy()), target.append(wanted[k]), weight.append(PHRASE_QUIET_WEIGHT)
        rows.append(row), target.append(0.0), weight.append(PHRASE_HOLD)
    w = np.sqrt(np.array(weight))[:, None]
    gains = np.clip(np.linalg.lstsq(np.array(rows) * w, np.array(target) * w[:, 0], rcond=None)[0], -PHRASE_MAX_GAIN_DB, PHRASE_MAX_GAIN_DB)
    gains[np.abs(gains) < 0.3] = 0.0
    if not gains.any():
        return audio, []
    frame = max(1, int(PHRASE_FRAME_S * rate))
    ramp = max(1, int(PHRASE_RAMP_S * rate))
    gain_db = np.zeros(len(audio), dtype=np.float64)                           # the gain at every sample: a phrase's own across it, a short ramp inside the pause between two phrases
    changed = []
    for k, p in enumerate(phrases):
        gain_db[p["a"] * frame: p["b"] * frame] = gains[k]
        if gains[k]:
            changed.append({"start_s": round(p["a"] * PHRASE_FRAME_S, 2), "end_s": round(p["b"] * PHRASE_FRAME_S, 2), "gain_db": round(float(gains[k]), 1)})
        if k + 1 < count:
            lo, hi = p["b"] * frame, phrases[k + 1]["a"] * frame
            middle = (lo + hi) // 2
            start, stop = max(lo, middle - ramp // 2), min(hi, middle + ramp // 2)
            gain_db[lo:start] = gains[k]
            gain_db[stop:hi] = gains[k + 1]
            if stop > start:
                gain_db[start:stop] = np.linspace(gains[k], gains[k + 1], stop - start)
    gain_db[: phrases[0]["a"] * frame] = gains[0]
    gain_db[phrases[-1]["b"] * frame:] = gains[-1]
    return (audio * (10.0 ** (gain_db / 20.0))).astype(np.float32), changed

# -- sags: the voice falling away inside a phrase ------------------------------------------------------------------------------------------------------------------------------------

SAG_WINDOW_S = 1.2          # the voice's level is read over this long, pauses left out
SAG_TRIGGER_DB = 2.5        # this far under the dub's usual speech level is a sag (job 52bd1eba 2:42 "the volume is low": the last seconds 6-9 dB under, with no pause for level_phrases to act at)
SAG_MAX_GAIN_DB = 9.0
SAG_EASE_S = 0.5            # the gain comes and goes over this long


def lift_sags(audio: np.ndarray, rate: int) -> tuple[np.ndarray, float]:
    """(the dub with every stretch where the voice sags under its usual level raised to it, seconds raised).  Upward only, so nothing that is loud enough changes; the gain is eased in and out."""
    audio = np.asarray(audio, dtype=np.float32)
    db = _frames_db(audio, rate)
    if len(db) < 100:
        return audio, 0.0
    voiced = (db >= _local_speech_level(db) - PHRASE_QUIET_DB) & (db > -60.0)
    if voiced.sum() < 100:
        return audio, 0.0
    usual = float(np.percentile(db[voiced], 75))
    half, least = int(SAG_WINDOW_S / PHRASE_FRAME_S / 2), int(0.25 / PHRASE_FRAME_S)
    lift = np.zeros(len(db))
    for i in range(len(db)):
        a, b = max(0, i - half), min(len(db), i + half)
        part = db[a:b][voiced[a:b]]
        if len(part) >= least:
            short = usual - float(np.percentile(part, 75))
            lift[i] = min(short, SAG_MAX_GAIN_DB) if short > SAG_TRIGGER_DB else 0.0
    if not lift.any():
        return audio, 0.0
    kernel = np.hanning(int(SAG_EASE_S / PHRASE_FRAME_S))
    lift = np.convolve(lift, kernel / kernel.sum(), mode="same")
    frame = max(1, int(PHRASE_FRAME_S * rate))
    out = audio * np.float32(10.0) ** (np.interp(np.arange(len(audio)) / frame, np.arange(len(lift)), lift).astype(np.float32) / 20.0)
    over = np.abs(out) > 0.9          # a raised peak is rounded off under full scale, never clipped
    out[over] = np.sign(out[over]) * (0.9 + 0.08 * np.tanh((np.abs(out[over]) - 0.9) / 0.08))
    return out.astype(np.float32), round(float((lift >= 1.5).sum()) * PHRASE_FRAME_S, 2)
