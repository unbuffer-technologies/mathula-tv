import numpy as np

from mathula_tv import voice_takes as vt

RATE = 24000


def _tone(seconds, hz=220.0, amp=0.3):
    t = np.arange(int(seconds * RATE)) / RATE
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def _noise(seconds, amp=0.01, seed=1):
    return (np.random.default_rng(seed).normal(0.0, amp, int(seconds * RATE))).astype(np.float32)


def _silence(seconds):
    return np.zeros(int(seconds * RATE), dtype=np.float32)


def test_a_breath_set_apart_from_the_last_word_by_a_quiet_frame_is_found():
    # "ngempela?" 0-0.5 s, a quiet 0.06 s, 0.12 s of exhale 27 dB under the speech, then silence and the next word at 1.2 s
    audio = np.concatenate([_tone(0.5), _silence(0.06), _noise(0.12), _silence(0.3)])
    found = vt.find_breaths(audio, RATE, [(0.0, 0.5)])
    assert len(found) == 1
    a, b = found[0]
    assert 0.50 <= a / RATE <= 0.62 and 0.66 <= b / RATE <= 0.78


def test_a_sound_that_runs_on_from_the_word_is_its_tail_not_a_breath():
    audio = np.concatenate([_tone(0.5), _noise(0.15), _silence(0.3)])
    assert vt.find_breaths(audio, RATE, [(0.0, 0.5)]) == []


def test_a_short_gap_or_a_sound_as_loud_as_speech_is_left_to_the_other_checks():
    audio = np.concatenate([_tone(0.5), _silence(0.06), _noise(0.12), _silence(0.02), _tone(0.4)])
    assert vt.find_breaths(audio, RATE, [(0.0, 0.5), (0.7, 1.1)]) == []          # the next word follows after 0.2 s: a pause that short is not looked at
    loud = np.concatenate([_tone(0.5), _silence(0.06), _noise(0.12, amp=0.25), _silence(0.3)])
    assert vt.find_breaths(loud, RATE, [(0.0, 0.5)]) == []


def test_the_breath_is_replaced_by_the_quiet_around_it():
    audio = np.concatenate([_tone(0.5), _silence(0.06), _noise(0.12), _silence(0.3)])
    found = vt.find_breaths(audio, RATE, [(0.0, 0.5)])
    cleaned = vt.quiet_over(audio, RATE, found)
    a, b = found[0]
    assert float(np.abs(cleaned[a + 480:b - 480]).max()) < float(np.abs(audio[a + 480:b - 480]).max()) * 0.5


def test_a_breath_may_start_one_frame_before_the_aligners_word_end_but_not_inside_the_word():
    # "ngempela?": the aligner's end (13.296 s in the real unit) and the breath's first frame (13.30 s) fall in the same 20 ms frame
    audio = np.concatenate([_tone(0.5), _silence(0.06), _noise(0.12), _silence(0.3)])
    assert len(vt.find_breaths(audio, RATE, [(0.0, 0.56)])) == 1
    assert vt.find_breaths(audio, RATE, [(0.0, 0.66)]) == []          # the aligner says the word runs on through the noise: it is the word's


def test_a_breath_is_taken_out_to_silence_with_short_fades():
    audio = np.concatenate([_tone(0.5), _silence(0.06), _noise(0.12), _silence(0.3)])
    found = vt.find_breaths(audio, RATE, [(0.0, 0.5)])
    cleaned = vt.silence_over(audio, RATE, found)
    a, b = found[0]
    assert float(np.abs(cleaned[a:b]).max()) == 0.0 and len(cleaned) == len(audio)
    assert float(np.abs(cleaned[:int(0.45 * RATE)]).max()) == float(np.abs(audio[:int(0.45 * RATE)]).max())          # the word is untouched


def test_a_breath_at_the_very_end_of_the_unit_audio_is_found_though_the_audio_ends_soon_after():
    audio = np.concatenate([_tone(0.5), _silence(0.06), _noise(0.12), _silence(0.04)])          # the unit's audio stops 0.2 s after the word
    found = vt.find_breaths(audio, RATE, [(0.0, 0.5)])
    assert len(found) == 1 and found[0][0] / RATE >= 0.5


def test_nothing_inside_a_unit_is_taken_for_a_breath_only_what_follows_the_last_word():
    # the aligner's word ends inside a unit are not exact (the final "thi" of "sikhathi" lay after its aligned end): a quiet-then-noise stretch after a word that another word follows is left alone
    audio = np.concatenate([_tone(0.5), _silence(0.06), _noise(0.12), _silence(0.52), _tone(0.4)])
    assert vt.find_breaths(audio, RATE, [(0.0, 0.5), (1.2, 1.6)]) == []
