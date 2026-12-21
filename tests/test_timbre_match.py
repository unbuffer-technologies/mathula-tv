import numpy as np

from mathula_tv import timbre_match as tm

RATE = 24000


def _speech(seconds: float, bright: float, seed: int) -> np.ndarray:
    """Pulsed noise with a given share of energy in the high band (a stand-in for a voice: loud bursts and quiet gaps)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    noise = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(noise)
    freq = np.fft.rfftfreq(n, 1 / RATE)
    spec *= np.where(freq > 2000, bright, 1.0) / (1.0 + freq / 800.0)
    shaped = np.fft.irfft(spec, n).astype(np.float32)
    envelope = (np.sin(np.arange(n) / RATE * 2 * np.pi * 3) > -0.3).astype(np.float32) * 0.9 + 0.02
    shaped = shaped / np.abs(shaped).max() * 0.3 * envelope
    return shaped


def _hf(audio: np.ndarray) -> float:
    speech = tm._speech_frames(audio, RATE)
    spec = np.abs(np.fft.rfft(speech * np.hanning(len(speech)))) ** 2
    freq = np.fft.rfftfreq(len(speech), 1 / RATE)
    return float(spec[freq > 2000].sum() / spec.sum())


def test_a_bright_dub_takes_the_source_speakers_dull_tone_and_keeps_its_level():
    source = _speech(20.0, 1.0, 1)
    dub = _speech(12.0, 6.0, 2)
    before_level = tm._speech_rms(dub, RATE)
    out, notes = tm.match([dub], ["A"], RATE, source, RATE, {"A": [(0.0, 20.0)]})
    assert _hf(out[0]) < _hf(dub) * 0.6
    assert abs(_hf(out[0]) - _hf(source)) < abs(_hf(dub) - _hf(source))
    assert abs(tm._speech_rms(out[0], RATE) / before_level - 1.0) < 0.05
    assert max(abs(g) for g in notes["A"]["gains_db"]) <= tm.MAX_GAIN_DB + 1e-6


def test_a_speaker_with_too_little_speech_is_left_as_it_is():
    source = _speech(20.0, 1.0, 3)
    dub = _speech(1.0, 6.0, 4)
    out, notes = tm.match([dub], ["A"], RATE, source, RATE, {"A": [(0.0, 20.0)]})
    assert notes == {} and np.array_equal(out[0], dub)


def test_each_speaker_is_matched_to_their_own_source():
    source = np.concatenate([_speech(10.0, 1.0, 5), _speech(10.0, 6.0, 6)])
    dull, bright = _speech(10.0, 3.0, 7), _speech(10.0, 3.0, 8)
    out, notes = tm.match([dull, bright], ["A", "B"], RATE, source, RATE, {"A": [(0.0, 10.0)], "B": [(10.0, 20.0)]})
    assert _hf(out[0]) < _hf(dull) < _hf(out[1]) + 1.0 and _hf(out[1]) > _hf(bright)
    assert set(notes) == {"A", "B"}
