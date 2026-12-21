"""Each speaker's dub has the tone of that speaker in the source (the same microphone, the same room): the long-term spectrum of the dub's speech is matched to the source's, band by band.

Why: the voice makes each reference clip's tone its own (job 1c6e163f: the reporter's dub kept 2% of its energy above 2 kHz, the guest's 6-14%, while in the source both are at 3-8% on one microphone), so the
listener heard the energy jump at every change of speaker.  The level is matched already (speech_level); this is the colour.

How: third-octave bands from 125 Hz to 6.3 kHz; the speech frames (the louder half of 50 ms frames) of the speaker's source windows and of the speaker's dub units give a spectrum each, the shape (every band
against the whole) is compared, and the difference is the gain curve: smoothed, at most MAX_GAIN_DB either way, held outside the bands.  Each unit is filtered with it (zero phase) and kept at the speech level it had.
A speaker with less than MIN_SPEECH_S of speech in the source or in the dub is left as it is."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

CENTRES = 125.0 * 2.0 ** (np.arange(0, 18) / 3.0)          # 125 Hz ... 6.35 kHz in thirds of an octave
MAX_GAIN_DB = 6.0
MIN_SPEECH_S = 4.0
FRAME_S = 0.05
NFFT = 2048


def _speech_frames(audio: np.ndarray, rate: int) -> np.ndarray:
    """The speech of ``audio`` as its louder half of 50 ms frames (the pauses and the room are the quieter half), joined; empty when there is none."""
    n = max(int(FRAME_S * rate), 1)
    count = len(audio) // n
    if count < 4:
        return np.zeros(0, dtype=np.float32)
    frames = audio[: count * n].reshape(count, n)
    level = np.sqrt((frames ** 2).mean(axis=1))
    live = level > 1e-5
    if live.sum() < 4:
        return np.zeros(0, dtype=np.float32)
    keep = level >= np.percentile(level[live], 50)
    return frames[keep & live].reshape(-1)


def band_shape(audio: np.ndarray, rate: int) -> tuple[np.ndarray, float] | None:
    """(the level of each band in dB against the whole of them, seconds of speech) for ``audio``, or None when there is too little speech."""
    speech = _speech_frames(np.asarray(audio, dtype=np.float32), rate)
    seconds = len(speech) / rate
    if seconds < MIN_SPEECH_S or len(speech) < NFFT * 2:
        return None
    window = np.hanning(NFFT).astype(np.float32)
    count = (len(speech) - NFFT) // (NFFT // 2) + 1
    power = np.zeros(NFFT // 2 + 1)
    for i in range(count):
        chunk = speech[i * (NFFT // 2): i * (NFFT // 2) + NFFT] * window
        power += np.abs(np.fft.rfft(chunk)) ** 2
    freq = np.fft.rfftfreq(NFFT, 1.0 / rate)
    edges = (CENTRES / 2.0 ** (1 / 6.0), CENTRES * 2.0 ** (1 / 6.0))
    bands = np.array([power[(freq >= lo) & (freq < hi)].sum() for lo, hi in zip(*edges)]) + 1e-12
    if freq[-1] < CENTRES[-1]:
        return None
    return 10.0 * np.log10(bands / bands.sum()), seconds


def gain_curve(source: np.ndarray, dub: np.ndarray, max_db: float = MAX_GAIN_DB, strength: float = 1.0) -> np.ndarray:
    """The dB each band of the dub is moved by to take the source's shape: the difference of the shapes, smoothed over neighbours, at most ``max_db`` either way."""
    raw = (np.asarray(source) - np.asarray(dub)) * float(strength)
    padded = np.concatenate([[raw[0]], raw, [raw[-1]]])
    smooth = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
    return np.clip(smooth, -max_db, max_db)


def apply_curve(audio: np.ndarray, rate: int, gains_db: np.ndarray) -> np.ndarray:
    """``audio`` filtered by the curve (zero phase: a gain per frequency, held below the first band and above the last), kept at the speech level it had."""
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) == 0:
        return audio
    size = 1 << int(math.ceil(math.log2(len(audio) + 1)))
    spec = np.fft.rfft(audio, size)
    freq = np.fft.rfftfreq(size, 1.0 / rate)
    gain = 10.0 ** (np.interp(np.log2(np.maximum(freq, 1.0)), np.log2(CENTRES), gains_db) / 20.0)
    out = np.fft.irfft(spec * gain, size)[: len(audio)].astype(np.float32)
    before, after = _speech_rms(audio, rate), _speech_rms(out, rate)
    if before > 1e-7 and after > 1e-7:
        out *= before / after          # the colour changes, the level does not
    return out


def _speech_rms(audio: np.ndarray, rate: int) -> float:
    speech = _speech_frames(audio, rate)
    return float(np.sqrt((speech ** 2).mean())) if len(speech) else 0.0


def match(pieces: Sequence[np.ndarray], speakers: Sequence[str], rate: int, source: np.ndarray, source_rate: int,
          windows: Mapping[str, Sequence[tuple[float, float]]], max_db: float = MAX_GAIN_DB) -> tuple[list[np.ndarray], dict[str, Any]]:
    """The units with each speaker's dub given that speaker's source tone.  ``pieces``/``speakers``: the dub's units and who speaks each; ``source``: the source's mono audio at ``source_rate``;
    ``windows``: {speaker: [(from_s, to_s)]} where that speaker talks in the source.  Returns (the units, {speaker: {"gains_db": [...], "source_hf": %, ...}})."""
    notes: dict[str, Any] = {}
    out = [np.asarray(p, dtype=np.float32) for p in pieces]
    for speaker in sorted(set(speakers)):
        cuts = [source[int(a * source_rate): int(z * source_rate)] for a, z in windows.get(speaker, [])]
        cuts = [c for c in cuts if len(c)]
        mine = [i for i, s in enumerate(speakers) if s == speaker]
        if not cuts or not mine:
            continue
        source_shape = band_shape(np.concatenate(cuts), source_rate)
        dub_shape = band_shape(np.concatenate([out[i] for i in mine]), rate)
        if source_shape is None or dub_shape is None:
            continue
        gains = gain_curve(source_shape[0], dub_shape[0], max_db)
        for i in mine:
            out[i] = apply_curve(out[i], rate, gains)
        notes[speaker] = {"gains_db": [round(float(g), 1) for g in gains], "centres_hz": [round(float(c)) for c in CENTRES]}
    return out, notes
