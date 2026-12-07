import numpy as np

from mathula_tv import speech_level as sl

RATE = 24000


def _voice(seconds: float, amplitude: float, pause_s: float = 0.0) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    tone = (np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32) * amplitude
    return np.concatenate([tone, np.zeros(int(pause_s * RATE), dtype=np.float32)])


def _db(a: np.ndarray) -> float:
    return sl.speech_db(a, RATE)[0]


def test_a_quiet_voice_and_a_loud_voice_are_brought_to_one_speech_level() -> None:
    quiet, loud = _voice(3.0, 0.05), _voice(3.0, 0.3)
    assert abs(_db(loud) - _db(quiet)) > 12                      # the problem: 15 dB between two voices
    a, b = sl.match([quiet, loud], RATE)
    assert abs(_db(a) - _db(b)) < 0.5                            # the gain is limited to 12 dB each way, and the two meet in the middle


def test_pauses_do_not_make_a_unit_louder_or_quieter() -> None:
    plain, with_rests = _voice(3.0, 0.1), _voice(3.0, 0.1, pause_s=3.0)
    assert abs(_db(plain) - _db(with_rests)) < 0.5               # the level is of the speech frames, not of the unit


def test_a_unit_with_almost_no_speech_keeps_its_gain() -> None:
    blip = _voice(0.1, 0.01)
    assert sl.speech_db(blip, RATE) is None
    assert sl.gain_for(None, -20.0) == 1.0
    out, = sl.match([blip], RATE)
    assert np.allclose(out, blip)


def test_a_step_in_loudness_across_a_pause_is_levelled_out_and_speech_is_left_alone() -> None:
    from mathula_tv import cut_audit

    gap = np.zeros(int(0.5 * RATE), dtype=np.float32)
    track = np.concatenate([_voice(3.0, 0.1), gap, _voice(3.0, 0.3), gap, _voice(3.0, 0.1)])      # a 9.5 dB step up and back down
    assert any(f["kind"] == "level_step" for f in cut_audit.find_seam_flags(track, RATE))
    fixed, moved = sl.level_phrases(track, RATE)
    assert moved and not any(f["kind"] == "level_step" for f in cut_audit.find_seam_flags(fixed, RATE))
    assert len(fixed) == len(track)
    steady = np.concatenate([_voice(3.0, 0.1), gap, _voice(3.0, 0.11), gap])                       # 0.8 dB apart: natural, untouched
    same, none = sl.level_phrases(steady, RATE)
    assert not none and np.array_equal(same, steady.astype(np.float32))


def test_level_phrases_never_changes_the_inside_of_a_phrase_by_ramping() -> None:
    gap = np.zeros(int(0.5 * RATE), dtype=np.float32)
    quiet, loud = _voice(3.0, 0.05), _voice(3.0, 0.4)
    fixed, moved = sl.level_phrases(np.concatenate([quiet, gap, loud, gap, loud]), RATE)
    ratio = fixed[: len(quiet)] / np.where(np.abs(quiet) > 1e-4, quiet, 1)
    assert np.allclose(ratio[np.abs(quiet) > 1e-3], ratio[np.abs(quiet) > 1e-3][0], rtol=1e-3)     # one gain across the whole phrase
