from __future__ import annotations

import numpy as np

from mathula_tv import voice_takes as vt

RATE = 24000


def _voiced(seconds: float, decay: bool = False) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    wave = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 8))
    return (0.2 * wave * (1.0 + 0.3 * np.sin(2 * np.pi * 3 * t)) * (np.linspace(1.0, 0.1, len(t)) if decay else 1.0)).astype(np.float32)


def _noise(seconds: float, level: float) -> np.ndarray:
    return (np.random.default_rng(3).normal(0.0, level, int(seconds * RATE))).astype(np.float32)


def test_noise_after_the_last_voiced_sound_is_cut_off_a_little_after_the_voice():
    core = np.concatenate([_voiced(1.0), _noise(0.2, 0.01)])
    cut = vt.breath_after(core, RATE, 1.0)
    assert cut is not None and 1.0 <= cut <= 1.1, cut


def test_a_word_that_just_decays_has_no_breath_to_cut():
    core = np.concatenate([_voiced(1.0), _voiced(0.2, decay=True)])
    assert vt.breath_after(core, RATE, 1.0) is None


def test_a_short_release_after_the_word_is_left():
    core = np.concatenate([_voiced(1.0), _noise(0.04, 0.01)])
    assert vt.breath_after(core, RATE, 1.0) is None


def test_the_voice_inside_the_word_is_never_cut_even_when_the_aligner_end_is_late():
    core = np.concatenate([_voiced(1.0), _noise(0.2, 0.01)])
    cut = vt.breath_after(core, RATE, 1.1)                                       # the aligner puts the end 0.1 s after the sound really stops: nothing before it is touched
    assert cut is None or cut >= 1.0


def test_a_take_with_a_hole_inside_a_word_costs_more_than_one_without():
    words = [{"text": "ngiyabonga", "start": 0.0 + 0.5 * i, "end": 0.4 + 0.5 * i} for i in range(6)]
    whole = _voiced(3.0)
    holed = whole.copy()
    holed[int(1.60 * RATE):int(1.80 * RATE)] = 0.0                                # 0.2 s of silence inside the fourth word (1.5-1.9 s)
    assert vt.word_defects(whole, RATE, words) == []
    found = vt.word_defects(holed, RATE, words, span=2)
    assert [d["kind"] for d in found] == ["hole_in_word"] and found[0]["span"] == 2 and vt.DEFECT_COST > 0
    assert vt.word_defects(holed, RATE, words[:2]) == []                          # too few timed words to judge
