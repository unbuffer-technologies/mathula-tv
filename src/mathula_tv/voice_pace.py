"""Pace the way OmniVoice has it: a reference clip is its text's weight over its length after OmniVoice's own preprocessing, and everything voiced from that clip runs at that many seconds a point.

The professional is the SABC isiZulu newsreader: clips of Ukhozi FM bulletins (SABC-CSIR SAMA corpus, SADiLaR 20.500.12185/689; 4744 clean news segments of 4-12 s, measured here the same way, 2026-12-24) run at
14.6 points a second, half the readers between 14.0 and 15.2.  A clip near that is preferred when the speaker has a good one.

The voice does not articulate at that rate as well as a person does: on the three densest passages of one dub, a clip at 14.2 was heard as rushed in 2 of 9 hearings as it is, in none slowed by 10% (crisp 8 of 9), and
crisp 9 of 9 at 15% with 2 hearing it drag (Gemini, blind).  So OmniVoice's own ``speed`` (which divides the length it fixes) slows a clip faster than 13.2 points a second down towards it, by 10% at most, and never
speeds a slower one up.  OMNIVOICE_PACE_TARGET sets that rate; 0 leaves every reference at its own pace.

Preprocessing: k2-fsa/OmniVoice e3c7218 (create_voice_clone_prompt, remove_silence, add_punctuation), written with numpy: quiet audio raised to RMS 0.1; a silence of 200 ms or more (-50 dBFS) capped at 400 ms;
100 ms kept in front and 200 ms behind; a full stop added to a text without end punctuation.
"""
from __future__ import annotations

import os

import numpy as np

from . import omnivoice_duration as od

NEWS_POINTS_PER_S = 14.6          # which clip to clone: the newsreaders' own pace
VOICE_POINTS_PER_S = 13.2          # what the voice is slowed towards
NEAR = 0.08          # a clip this close to the target pace needs nothing more
DEADBAND = 0.02          # a smaller gap than this is left alone
SPEED_MIN, SPEED_MAX = 0.90, 1.0
END = set(".,!?;:\"'…。，！？；：”’）)]}》】")
_THRESH_DB, _MID_MS, _LEAD_MS, _TRAIL_MS, _SEEK_MS = -50.0, 200, 100, 200, 10


def target() -> float:
    """The points a second the voice is slowed towards; 0 for none."""
    try:
        return max(0.0, float(os.environ.get("OMNIVOICE_PACE_TARGET") or VOICE_POINTS_PER_S))
    except ValueError:
        return VOICE_POINTS_PER_S


def _db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-12)) if len(x) else -120.0


def _cap_silences(x: np.ndarray, ms: int) -> np.ndarray:
    total = len(x) // ms
    if total < _MID_MS:
        return x
    cum = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    starts = list(range(0, total - _MID_MS + 1, _SEEK_MS))
    if starts[-1] != total - _MID_MS:
        starts.append(total - _MID_MS)
    silent: list[list[int]] = []
    for s in starts:
        if 10 * np.log10((cum[(s + _MID_MS) * ms] - cum[s * ms]) / (_MID_MS * ms) + 1e-24) <= _THRESH_DB:
            if silent and s <= silent[-1][1]:
                silent[-1][1] = s + _MID_MS
            else:
                silent.append([s, s + _MID_MS])
    if not silent:
        return x
    loud, prev = [], 0
    for a, b in silent:
        loud.append([prev, a])
        prev = b
    if prev != total:
        loud.append([prev, total])
    ranges = [[a - _MID_MS, b + _MID_MS] for a, b in loud if b > a]
    for first, second in zip(ranges, ranges[1:]):
        if second[0] < first[1]:
            first[1] = second[0] = (first[1] + second[0]) // 2
    return np.concatenate([x[max(a, 0) * ms: min(b, total) * ms] for a, b in ranges]) if ranges else x[:0]


def _edges(x: np.ndarray, ms: int) -> np.ndarray:
    def quiet(y: np.ndarray) -> int:
        step, i = 10 * ms, 0
        while i + step <= len(y) and _db(y[i:i + step]) < _THRESH_DB:
            i += step
        return i

    x = x[max(0, quiet(x) - _LEAD_MS * ms):]
    back = x[::-1]
    return back[max(0, quiet(back) - _TRAIL_MS * ms):][::-1]


def clip_points_per_s(audio: np.ndarray, rate: int, text: str) -> float | None:
    """The points a second OmniVoice voices anything cloned from this clip at; None for a clip with no speech or text."""
    x = np.asarray(audio, dtype=np.float32)
    x = x.mean(axis=1) if x.ndim > 1 else x
    if not len(x) or not str(text or "").strip():
        return None
    rms = float(np.sqrt(np.mean(x ** 2)))
    if 0 < rms < 0.1:
        x = x * 0.1 / rms
    ms = int(rate) // 1000
    x = _edges(_cap_silences(x, ms), ms)
    text = str(text).strip()
    if text[-1] not in END:
        text += "."
    seconds = len(x) / rate
    return od.weight(text) / seconds if seconds > 0.5 else None


def speed_for(points_per_s: float | None, goal: float | None = None) -> float:
    """OmniVoice's speed for a voice whose clip runs at ``points_per_s``: what slows it to the target, by no more than SPEED_MIN; 1.0 for a clip at or under it."""
    goal = target() if goal is None else goal
    if not goal or not points_per_s:
        return 1.0
    speed = goal / points_per_s
    if abs(speed - 1.0) <= DEADBAND:
        return 1.0
    return round(min(SPEED_MAX, max(SPEED_MIN, speed)), 3)
