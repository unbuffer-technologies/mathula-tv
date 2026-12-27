import numpy as np

from mathula_tv import speech_level as sl


def test_a_sag_inside_a_phrase_is_raised_and_the_rest_is_left():
    rate = 24000
    rng = np.random.default_rng(3)
    noise = lambda s, level: rng.normal(0, level, int(s * rate)).astype(np.float32)
    audio = np.concatenate([noise(6.0, 0.15), noise(3.0, 0.06), noise(6.0, 0.15)])          # 8 dB down for 3 s, no pause either side
    out, raised = sl.lift_sags(audio, rate)
    rms = lambda x: float(np.sqrt((x ** 2).mean()))
    assert raised >= 2.0
    assert rms(out[7 * rate: 8 * rate]) > 2.0 * rms(audio[7 * rate: 8 * rate])
    assert abs(rms(out[2 * rate: 4 * rate]) / rms(audio[2 * rate: 4 * rate]) - 1.0) < 0.02
    assert np.abs(out).max() < 0.99


def test_an_even_dub_is_not_touched():
    rng = np.random.default_rng(4)
    audio = rng.normal(0, 0.1, 24000 * 8).astype(np.float32)
    out, raised = sl.lift_sags(audio, 24000)
    assert raised == 0.0 and np.array_equal(out, audio)
