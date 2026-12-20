"""The source recording's own room tone, to fill the silence between two generations of the voice.

OmniVoice is run span by span and each span is padded with exact digital zero, so between two spans of one unit the audio does not pause, it drops out: a hard black bar in the spectrogram
(prod-119: twelve of them, 0.35-0.43 s each, one at 0:27).  A real recording never goes to zero: there is always a floor of room sound.  This takes that floor from the job's own source audio (its
quietest second, not digital silence) and fills the joins with it at the level the source had it relative to its speech.  Only silence is replaced; no speech is touched.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

RATE = 24000
TONE_S = 1.0                 # the length of the sample of floor that is looped
FRAME_S = 0.05
MIN_DELTA_DB = float(os.environ.get("MATHULA_ROOM_TONE_MIN_DELTA") or 40.0)          # 40 unless a run is made to try the source's own distance (job 66b33a83, 2026-12-19: its pauses sit 25 dB under its speech, the dub's gaps 32); the floor is at least this far under the speech (a noisier source is not copied hiss for hiss; 2c3d4824's floor was a murmur 30 dB under, heard as a mumble coming and going)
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
    return fill_under_fades(out, rate, tone, delta_db, speech_db), filled / rate


UNDER_FRAME_S = 0.005          # the level of the dub is read in frames of this length
UNDER_FRACTION = 0.8           # a frame quieter than this fraction of the room tone's own level is short of it


def fill_under_fades(track: np.ndarray, rate: int, tone: np.ndarray, delta_db: float, speech_db: float) -> np.ndarray:
    """The dub with the room tone raised wherever it falls short of the room's own level, smoothly and by what is missing.  ``bed`` fills exact digital zero, but a word fades down to zero over its last tens of
    milliseconds, and in that stretch the dub is quieter than the room it sits in: a one-frame notch of 10 dB below the floor between the word and the room (job e323ddc4 0:31 "manje", the end of every faded word,
    the start of every word after a fade-in).  Under speech nothing is added; in a stretch the room tone already fills (about its own level) nothing is added either."""
    track = np.asarray(track, dtype=np.float32)
    if len(track) < int(0.05 * rate) or len(tone) == 0:
        return track
    body = fill(len(track), tone, delta_db, speech_db)
    level = float(np.sqrt((body ** 2).mean())) if len(body) else 0.0
    if level <= 0.0:
        return track
    hop = max(1, int(UNDER_FRAME_S * rate))
    count = len(track) // hop
    env = np.sqrt((track[: count * hop].reshape(count, hop) ** 2).mean(axis=1))
    short = np.clip(1.0 - env / (UNDER_FRACTION * level), 0.0, 1.0)
    weight = np.repeat(short, hop)
    weight = np.concatenate([weight, np.full(len(track) - len(weight), short[-1] if count else 0.0)]).astype(np.float32)
    weight = np.convolve(weight, np.ones(hop, dtype=np.float32) / hop, mode="same").astype(np.float32)          # no step where it comes in
    return (track + weight * body).astype(np.float32)


# -- the voice's own noise carried through its pauses ---------------------------------------------------------------------------------------------------------------------------------

FLOOR_FRAME = 1024              # the voice's noise is read from a short-time spectrum (a frame is 43 ms at 24 kHz, a hop a quarter of it)
FLOOR_HOP = 256
FLOOR_REACH_S = 1.5             # the speech this far either side of a pause is where its noise is read
FLOOR_LOW_PERCENTILE = 10.0     # per frequency, the quiet frames of that speech: noise with nothing over it (the speech is over it in the rest)
FLOOR_BIAS = 0.105              # the 10th percentile of the power of Gaussian noise is this fraction of its mean (-ln 0.9): the noise's mean level is the percentile divided by it
FLOOR_SMOOTH_BINS = 9           # the noise spectrum is smoothed over this many bins, so a voice's harmonics are not copied into the pause as a tone
FLOOR_VOICE_HZ = 300.0           # below this the quiet frames still hold a voice's harmonics: the floor there is taken from the band above
FLOOR_MIN_FRAMES = 30           # a side with less speech than this (0.3 s) has no noise of its own to read
FLOOR_MARGIN_DB = 3.0           # the floor laid in a pause is this far under the noise read from the speech (it is the haze, not a second voice)
FLOOR_RAMP_S = 0.02             # it comes in and out over this long at each end of the pause
FLOOR_MIN_PAUSE_S = 0.10        # a pause is quiet at least this long (speech_level.PHRASE_PAUSE_S)
FLOOR_TAG = "voice-floor-v1"


def _stft_power(audio: np.ndarray) -> np.ndarray:
    window = np.hanning(FLOOR_FRAME).astype(np.float32)
    count = 1 + max(0, (len(audio) - FLOOR_FRAME) // FLOOR_HOP)
    index = np.arange(FLOOR_FRAME)[None, :] + FLOOR_HOP * np.arange(count)[:, None]
    padded = np.pad(audio, (0, max(0, int(index.max()) + 1 - len(audio))))
    return np.abs(np.fft.rfft(padded[index] * window, axis=1)) ** 2


def _noise_power(power: np.ndarray, rows: np.ndarray, rate: int) -> np.ndarray | None:
    """The mean noise power per frequency bin read from the quiet frames among ``rows`` of the short-time spectrum, or None when there are too few frames."""
    if len(rows) < FLOOR_MIN_FRAMES:
        return None
    low = np.percentile(power[rows], FLOOR_LOW_PERCENTILE, axis=0) / FLOOR_BIAS
    kernel = np.ones(FLOOR_SMOOTH_BINS) / FLOOR_SMOOTH_BINS
    shape = np.exp(np.convolve(np.pad(np.log(low + 1e-20), (FLOOR_SMOOTH_BINS // 2,) * 2, mode="edge"), kernel, mode="valid"))
    below, above = int(FLOOR_VOICE_HZ * FLOOR_FRAME / rate), int(2 * FLOOR_VOICE_HZ * FLOOR_FRAME / rate)
    shape[:below] = np.minimum(shape[:below], shape[below:above].mean())          # under the voice's lowest pitch the percentile still holds the tails of its harmonics: that is a rumble in the pause, not haze
    return shape


def _noise_from(shape: np.ndarray, length: int, seed: int) -> np.ndarray:
    """``length`` samples of steady noise whose short-time power per bin is ``shape`` (the same units as ``_stft_power``)."""
    window = np.hanning(FLOOR_FRAME)
    rng = np.random.default_rng(seed)
    n = max(length, FLOOR_FRAME)
    freqs = np.fft.rfftfreq(n, 1.0 / FLOOR_FRAME)
    amplitude = np.sqrt(np.interp(freqs, np.arange(len(shape)), shape))
    spectrum = amplitude * np.exp(2j * np.pi * rng.random(len(freqs)))
    spectrum[0] = 0.0
    out = np.fft.irfft(spectrum, n=n)
    variance = float(shape.sum() * 2.0 / (FLOOR_FRAME * float((window ** 2).sum())))         # the sum of a frame's bin powers is the frame's energy (Parseval): the noise's variance follows from it
    out = out / (float(out.std()) + 1e-12) * np.sqrt(variance)
    return out[:length].astype(np.float32)


def voice_floor(track: np.ndarray, rate: int, *, margin_db: float = FLOOR_MARGIN_DB) -> tuple[np.ndarray, list[dict[str, float]]]:
    """The dub with the voice's own noise carried through its pauses.

    OmniVoice's speech carries a broadband haze (a clone of the reference clip's room and microphone); the pause between two spans is exact zero, and what fills it (``bed``, ``fill``) is the *source's* floor
    40 dB under the speech, band-limited.  The ear hears the haze stop dead at every pause and start again with the next word (job 379b79a7, the speaker recorded through a noisier microphone: a black bar in the
    spectrogram at each pause).  A recording's noise does not stop for a pause: here each pause is filled with steady noise of the colour and level of the haze in the speech on either side of it (the quiet
    frames of the 1.5 s either side, per frequency), faded from the one speaker's noise to the next across a long pause between two units, and ``margin_db`` under it.  Speech is not touched; only quiet stretches of
    at least 0.1 s get noise.  Returns (the audio, [{start_s, end_s, db}] of what was filled, db = the level laid in)."""
    from . import speech_level as sl

    audio = np.asarray(track, dtype=np.float32)
    db = sl._frames_db(audio, rate)
    if len(db) < 50:
        return audio, []
    frame_s = sl.PHRASE_FRAME_S
    quiet = db < sl._local_speech_level(db) - sl.PHRASE_QUIET_DB
    edges = np.diff(np.concatenate(([0], quiet.astype(np.int8), [0])))
    pauses = [(int(a), int(b)) for a, b in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]) if (b - a) * frame_s >= FLOOR_MIN_PAUSE_S]
    if not pauses:
        return audio, []
    power = _stft_power(audio)
    times = (np.arange(len(power)) * FLOOR_HOP + FLOOR_FRAME / 2) / rate
    speaking = np.ones(len(power), dtype=bool)                              # a short-time frame is speech unless it lies in a pause
    for a, b in pauses:
        speaking[(times >= a * frame_s) & (times <= b * frame_s)] = False
    out = audio.copy()
    laid = []
    for a, b in pauses:
        start_s, end_s = a * frame_s, b * frame_s
        left = _noise_power(power, np.nonzero(speaking & (times >= start_s - FLOOR_REACH_S) & (times < start_s))[0], rate)
        right = _noise_power(power, np.nonzero(speaking & (times > end_s) & (times <= end_s + FLOOR_REACH_S))[0], rate)
        if left is None and right is None:
            continue
        left, right = (left if left is not None else right), (right if right is not None else left)
        first, last = int(start_s * rate), min(len(out), int(end_s * rate))
        length = last - first
        if length <= 0:
            continue
        scale = 10.0 ** (-margin_db / 10.0)
        noise_left = _noise_from(left * scale, length, first)
        noise_right = _noise_from(right * scale, length, first + 1)
        t = np.linspace(0.0, 1.0, length, dtype=np.float32)
        body = noise_left * np.cos(t * np.pi / 2) + noise_right * np.sin(t * np.pi / 2)       # equal power across the change from one side's noise to the other's
        ramp = min(length // 2, int(FLOOR_RAMP_S * rate))
        if ramp > 0:
            body[:ramp] *= np.linspace(0.0, 1.0, ramp, dtype=np.float32)
            body[-ramp:] *= np.linspace(1.0, 0.0, ramp, dtype=np.float32)
        out[first:last] += body
        laid.append({"start_s": round(start_s, 2), "end_s": round(end_s, 2), "db": round(20.0 * float(np.log10(float(np.sqrt((body ** 2).mean())) + 1e-9)), 1)})
    return out, laid
