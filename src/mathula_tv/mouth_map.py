"""Where the source's mouth is open, measured on the audio, and the English word times corrected by it.

The recogniser's word times come from a model that has never heard silence: after a stop it gives the next word the whole silence as its own length ("But" 14.54-15.26 s with the speaker silent from 14.7 to 15.4 s, job e323ddc4)
and it drops a short "So,", so every check that reads the gaps between WORDS (the holds, the sentence ends, the placement of the blocks, the score of how much the dub talks over his silence) is blind to a pause that sits
inside a word's span.  The audio has no such blindness: a stretch where its level is within a few dB of the room's is a stretch where nobody speaks.

``silences``      the stretches (start_s, end_s) of the audio of at least ``minimum_s`` where nothing is said (level under the room's by ``MARGIN_DB``, short stop-consonant dips closed, tiny blips ignored).
``refine_words``  the timed words with their edges moved out of those silences: a word that starts inside a silence starts where the sound does, one that ends inside one ends where the sound stops, and one
                  with a silence in its middle ends where the silence begins (the rest of its span is not it).  Nothing else changes, and no word is added or dropped.

Measurements only: nothing here decides what the dub says.  Two voices in one recording (a witness's "Mhm" in the questioner's pause) make the audio busier than the questioner's mouth, never quieter, so a silence
found here is a silence of every speaker.
"""
from __future__ import annotations

import wave
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

HOP_S = 0.01
FRAME_S = 0.03
MARGIN_DB = 11.0               # sound is anything this far above the room's level (the 10th percentile of the frames)
CLOSE_GAP_S = 0.12             # a dip shorter than this inside speech is a consonant, not a stop
MIN_SOUND_S = 0.06             # a blip shorter than this is not a word
MIN_SILENCE_S = 0.25           # shorter stretches say nothing about a hold
EDGE_S = 0.04                  # a word keeps at least this much after a correction


def read_mono(path: Path | str) -> tuple[np.ndarray, int]:
    """The audio of ``path`` as mono float32 and its rate (a wav; soundfile when it is there, the wave module for plain PCM)."""
    try:
        import soundfile as sf

        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        return data.mean(axis=1).astype("float32"), int(rate)
    except ImportError:
        with wave.open(str(path), "rb") as f:
            rate, channels, width = f.getframerate(), f.getnchannels(), f.getsampwidth()
            raw = np.frombuffer(f.readframes(f.getnframes()), dtype={1: np.uint8, 2: np.int16, 4: np.int32}[width]).astype("float32")
        raw = raw.reshape(-1, channels).mean(axis=1)
        return (raw / float(2 ** (8 * width - 1))).astype("float32"), int(rate)


def levels(audio: np.ndarray, rate: int) -> np.ndarray:
    """The level in dB of each ``HOP_S`` step (a ``FRAME_S`` window centred on it)."""
    hop, frame = max(1, int(rate * HOP_S)), max(1, int(rate * FRAME_S))
    x = np.asarray(audio, dtype="float32")
    if len(x) < frame:
        return np.zeros(0, dtype="float32")
    squares = np.concatenate([[0.0], np.cumsum(x.astype("float64") ** 2)])
    starts = np.arange(0, len(x) - frame + 1, hop)
    power = (squares[starts + frame] - squares[starts]) / frame
    return (10.0 * np.log10(np.maximum(power, 1e-10))).astype("float32")


def sound_runs(db: np.ndarray, *, margin_db: float = MARGIN_DB) -> list[tuple[float, float]]:
    """The stretches (start_s, end_s) where there is sound: above the room's level by ``margin_db``, dips under ``CLOSE_GAP_S`` closed, blips under ``MIN_SOUND_S`` dropped."""
    if not len(db):
        return []
    room = float(np.percentile(db, 10))
    active = db > room + margin_db
    runs: list[list[int]] = []
    start = None
    for i, on in enumerate(active):
        if on and start is None:
            start = i
        elif not on and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(active)])
    merged: list[list[int]] = []
    for run in runs:
        if merged and (run[0] - merged[-1][1]) * HOP_S < CLOSE_GAP_S:
            merged[-1][1] = run[1]
        else:
            merged.append(run)
    return [(round(a * HOP_S + FRAME_S / 2, 3), round(b * HOP_S + FRAME_S / 2, 3)) for a, b in merged if (b - a) * HOP_S >= MIN_SOUND_S]


def silences(audio: np.ndarray, rate: int, *, minimum_s: float = MIN_SILENCE_S) -> list[tuple[float, float]]:
    """The stretches (start_s, end_s) of at least ``minimum_s`` where nothing is said (between the sound runs; the start and the end of the recording are not silences of a speaker)."""
    runs = sound_runs(levels(audio, rate))
    return [(a_end, b_start) for (_, a_end), (b_start, _) in zip(runs, runs[1:]) if b_start - a_end >= minimum_s]


def held_inside(quiet: Sequence[tuple[float, float]], start_s: float, end_s: float, *, minimum_s: float = 0.5, edge_s: float = 0.1) -> float:
    """The seconds of ``quiet`` inside the window [start_s, end_s] that are stretches of ``minimum_s`` or more once clipped to the window, not counting a silence that runs to the window's edge (the window's own edge says nothing)."""
    total = 0.0
    for a, b in quiet:
        a, b = max(a, start_s), min(b, end_s)
        if b - a >= minimum_s and a > start_s + edge_s and b < end_s - edge_s:
            total += b - a
    return round(total, 3)


def refine_words(words: Sequence[Mapping[str, Any]], quiet: Sequence[tuple[float, float]], runs: Sequence[tuple[float, float]] = ()) -> list[dict[str, Any]]:
    """``words`` (``start``/``end`` in seconds) with the edges moved out of ``quiet`` (see ``silences``); ``refined`` is True on a word that moved.  With the audio's sound ``runs`` (``sound_runs``) a word that lies
    wholly inside a silence is put on the nearest run of sound that no word covers (the recogniser timed a short "with" at 64.76 s in a silence from 64.5 to 65.8 s; the sound that is the word is the 0.3 s run
    at 64.2 s that no word covered)."""
    out = [{**w, "raw_start": float(w["start"]), "raw_end": float(w["end"])} for w in words]          # the recogniser's own times stay beside the refined ones (which window a word belongs to is judged on them)
    for word in out:
        start, end = float(word["start"]), float(word["end"])
        for a, b in quiet:
            if b <= start or a >= end:
                continue
            if a <= start < b and b < end - EDGE_S:
                start = b                                    # it starts in a silence: it starts where the sound does
            elif a < end <= b and a > start + EDGE_S:
                end = a                                      # it ends in a silence: it ends where the sound stops
            elif start < a and b < end and a > start + EDGE_S:
                end = a                                      # a silence in its middle: the word is the sound before it
        if abs(start - float(word["start"])) > 1e-6 or abs(end - float(word["end"])) > 1e-6:
            word["start"], word["end"], word["refined"] = round(start, 3), round(end, 3), True
    if runs:
        covered = lambda a, b: any(float(w["start"]) < b and float(w["end"]) > a for w in words)          # judged on the recogniser's own times
        for word, original in zip(out, words):
            start, end = float(word["start"]), float(word["end"])
            if not any(a <= start and end <= b for a, b in quiet):
                continue
            free = [(a, b) for a, b in runs if not covered(a, b) and min(abs(a - end), abs(b - start)) <= 1.0]
            if not free:
                continue
            a, b = min(free, key=lambda r: min(abs(r[0] - end), abs(r[1] - start)))
            length = min(end - start, b - a)
            word["start"], word["end"], word["refined"] = round(a, 3), round(a + length, 3), True
    return out


_CACHE: dict[str, list[tuple[float, float]]] = {}
_RUNS: dict[str, list[tuple[float, float]]] = {}


def silences_of(path: Path | str | None) -> list[tuple[float, float]]:
    """The silences of the recording at ``path`` (measured once per file); [] when it cannot be read."""
    if not path:
        return []
    key = str(path)
    if key not in _CACHE:
        try:
            audio, rate = read_mono(key)
            runs = sound_runs(levels(audio, rate))
            _RUNS[key] = runs
            _CACHE[key] = [(a_end, b_start) for (_, a_end), (b_start, _) in zip(runs, runs[1:]) if b_start - a_end >= MIN_SILENCE_S]
        except Exception:                      # noqa: BLE001 - no audio, no correction: the words stand as the recogniser gave them
            _CACHE[key], _RUNS[key] = [], []
    return _CACHE[key]


def runs_of(path: Path | str | None) -> list[tuple[float, float]]:
    """The runs of sound of the recording at ``path`` (measured with ``silences_of``)."""
    if not path:
        return []
    silences_of(path)
    return _RUNS.get(str(path), [])
