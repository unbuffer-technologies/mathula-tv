"""The source recording's own room tone, to fill the silence between two generations of the voice.

OmniVoice is run span by span and each span is padded with exact digital zero, so between two spans of one unit the audio does not pause, it drops out: a hard black bar in the spectrogram
(prod-119: twelve of them, 0.35-0.43 s each, one at 0:27).  A real recording never goes to zero: there is always a floor of room sound.  This takes that floor from the job's own source audio (its
quietest second, not digital silence) and fills the joins with it at the level the source had it relative to its speech.  Only silence is replaced; no speech is touched.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

RATE = 24000
TONE_S = 1.0                 # the length of the sample of floor that is looped
FRAME_S = 0.05
MIN_DELTA_DB = 40.0          # the floor is at least this far under the speech (a noisier source is not copied hiss for hiss; 2c3d4824's floor was a murmur 30 dB under, heard as a mumble coming and going)
MAX_DELTA_DB = 60.0          # and never so far under that it is just zero again
FADE_S = 0.03
STEADY_WINDOWS_S = (1.0, 0.6, 0.4)   # a steady stretch this long is looped; a source that is never steady for a whole second may still have a steady 0.6 s (the flat floor after a breath)
STEADY_DB = 6.0              # the floor must be steady: no frame of it more than this far from the quietest frame of the same second (a breath, a click or a word's tail is not a floor)
SYNTH_S = 4.0                # the floor is rebuilt as steady noise this long: a copy of the source's second repeats every second, and if it holds a murmur the murmur repeats too
SMOOTH_HZ = 120.0            # the source's spectrum is smoothed over this width, so a voice's harmonics and a hum's lines are lost and only the colour of the room remains
VERSION = 4  # 4 rebuilds the floor as noise of the source's colour (2c3d4824: a looped 0.6 s of background murmur was heard as a mumble in every gap);                  # 1 took the quietest second whatever it held: on the Mbalula clip it began with 0.15 s of breath-like hiss that every join then repeated (a breath after every sentence)


def _resample(mono: np.ndarray, rate: int) -> np.ndarray:
    if rate == RATE:
        return mono.astype(np.float32)
    if rate % RATE == 0:
        factor = rate // RATE
        return mono[: len(mono) // factor * factor].reshape(-1, factor).mean(axis=1).astype(np.float32)
    return np.interp(np.linspace(0, len(mono) - 1, int(len(mono) * RATE / rate)), np.arange(len(mono)), mono).astype(np.float32)


def find_room_tone(audio_path: Path | str) -> tuple[np.ndarray, float]:
    """(a second of the source's quietest non-silent stretch at 24 kHz with its mean removed, how many dB it is below the source's speech).  A source with no floor gives a silent tone."""
    info = sf.info(str(audio_path))
    audio, rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    mono = _resample(audio.mean(axis=1), int(info.samplerate))
    frame = int(FRAME_S * RATE)
    count = len(mono) // frame
    if count < int(TONE_S / FRAME_S) + 2:
        return np.zeros(int(TONE_S * RATE), dtype=np.float32), MAX_DELTA_DB
    db = 20.0 * np.log10(np.sqrt((mono[: count * frame].reshape(count, frame) ** 2).mean(axis=1)) + 1e-9)
    speech = float(np.median(db[db > np.percentile(db, 40)]))
    live = db > -100.0                                           # not digital zero
    best, window = None, int(TONE_S / FRAME_S)
    for seconds in STEADY_WINDOWS_S:                             # the longest steady stretch there is, then shorter ones
        size = int(round(seconds / FRAME_S))
        if count < size + 2:
            continue
        means = np.convolve(db, np.ones(size) / size, mode="valid")
        ok = np.convolve(live.astype(float), np.ones(size), mode="valid") >= size
        spread = np.array([db[i: i + size].max() - db[i: i + size].min() for i in range(len(means))])        # how much the stretch moves: a steady floor moves little
        steady = ok & (spread <= STEADY_DB)
        if steady.any():
            best, window = int(np.argmin(np.where(steady, means, np.inf))), size
            break
    if best is None:                                             # nothing is steady: the quietest second, as before
        window = int(TONE_S / FRAME_S)
        means = np.convolve(db, np.ones(window) / window, mode="valid")
        ok = np.convolve(live.astype(float), np.ones(window), mode="valid") >= window
        if not ok.any():
            return np.zeros(int(TONE_S * RATE), dtype=np.float32), MAX_DELTA_DB
        best = int(np.argmin(np.where(ok, means, np.inf)))
    means = np.convolve(db, np.ones(window) / window, mode="valid")
    tone = mono[best * frame: best * frame + window * frame].copy()
    tone = steady_floor(tone - float(tone.mean()))
    delta = float(np.clip(speech - float(means[best]), MIN_DELTA_DB, MAX_DELTA_DB))
    return tone, delta


def steady_floor(tone: np.ndarray) -> np.ndarray:
    """Steady noise (SYNTH_S long) with the colour of ``tone``: its spectrum averaged over short frames and smoothed over SMOOTH_HZ, with random phase.  What a floor is for is that the dub never drops to
    digital zero; a copy of the source's own stretch is also whatever happened in it (chatter in the next room, a cough), and looped it is heard as a mumble that comes and goes with every gap.  The same
    tone always gives the same noise.  A silent tone stays silent."""
    tone = np.asarray(tone, dtype=np.float64)
    if len(tone) < 256 or not np.any(tone):
        return tone.astype(np.float32)
    size = 512
    hop = size // 2
    window = np.hanning(size)
    frames = [tone[i: i + size] * window for i in range(0, len(tone) - size + 1, hop)] or [np.pad(tone, (0, max(0, size - len(tone))))[:size] * window]
    power = np.mean([np.abs(np.fft.rfft(f)) ** 2 for f in frames], axis=0)
    width = max(1, int(round(SMOOTH_HZ / (RATE / size))))
    power = np.convolve(np.pad(power, (width, width), mode="edge"), np.ones(2 * width + 1) / (2 * width + 1), mode="valid")
    length = int(SYNTH_S * RATE)
    freqs = np.fft.rfftfreq(length, 1.0 / RATE)
    amplitude = np.sqrt(np.interp(freqs, np.fft.rfftfreq(size, 1.0 / RATE), power))
    rng = np.random.default_rng(int(np.abs(tone).sum() * 1e6) % (2 ** 32))
    spectrum = amplitude * np.exp(2j * np.pi * rng.random(len(freqs)))
    spectrum[0] = 0.0
    out = np.fft.irfft(spectrum, n=length)
    out -= out.mean()
    return (out / (np.sqrt((out ** 2).mean()) + 1e-12) * np.sqrt((tone ** 2).mean())).astype(np.float32)


def tile(tone: np.ndarray, length: int) -> np.ndarray:
    """The tone looped to ``length`` samples, each seam crossfaded so the loop has no click."""
    if length <= 0:
        return np.zeros(0, dtype=np.float32)
    if len(tone) == 0 or not np.any(tone):
        return np.zeros(length, dtype=np.float32)
    fade = min(len(tone) // 4, int(0.1 * RATE))
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    out = tone.copy()
    while len(out) < length:
        out = np.concatenate([out[:-fade], out[-fade:] * (1.0 - ramp) + tone[:fade] * ramp, tone[fade:]])
    return out[:length]


def fill(length_samples: int, tone: np.ndarray, delta_db: float, speech_db: float) -> np.ndarray:
    """``length_samples`` of room tone, level ``delta_db`` under ``speech_db`` (the dub's own speech level), with short fades at both ends so it does not click on and off."""
    body = tile(tone, length_samples)
    rms = float(np.sqrt((body ** 2).mean())) if len(body) else 0.0
    if rms <= 0.0:
        return body
    target = 10.0 ** ((speech_db - delta_db) / 20.0)
    body = body * (target / rms)
    fade = min(len(body) // 2, int(FADE_S * RATE))
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        body[:fade] *= ramp
        body[-fade:] *= ramp[::-1]
    return body.astype(np.float32)


def describe(tone: np.ndarray, delta_db: float) -> dict[str, Any]:
    return {"tone_rms_db": round(20.0 * float(np.log10(np.sqrt((tone ** 2).mean()) + 1e-9)), 1), "below_speech_db": round(delta_db, 1)}


def bed(track: np.ndarray, rate: int, tone: np.ndarray, delta_db: float, *, min_s: float = 0.01) -> tuple[np.ndarray, float]:
    """(the dub with the room tone laid into every stretch of exact digital silence, seconds filled).  Between two units, and in front of the first and behind the last, the dub is zero: the picture's
    sound drops to nothing for a second or two and comes back (prod-y1 3:14: 1.6 s of -120 dB after a unit, heard as the sound dying).  The joins inside a unit are already filled (voice_takes.assemble);
    this fills the rest, at the same level under the dub's own speech, so the room never goes away.  The source's room tone, never made-up noise."""
    track = np.asarray(track, dtype=np.float32)
    live = np.abs(track) > 1e-6
    if not live.any() or len(tone) == 0:
        return track, 0.0
    speech_db = 20.0 * float(np.log10(np.sqrt((track[live] ** 2).mean()) + 1e-9))
    zero = np.abs(track) < 1e-7
    edges = np.diff(np.concatenate(([0], zero.astype(np.int8), [0])))
    out, filled = track.copy(), 0
    for a, b in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
        if b - a >= int(min_s * rate):
            out[a:b] += fill(int(b - a), tone, delta_db, speech_db)
            filled += int(b - a)
    return out, filled / rate
