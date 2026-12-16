"""A silence of 0.15 s or more inside a word is the voice breaking (jobs 697457bd and 831d12b8 had 35 and 11): it is cut down to a stop's closure, and the times after it move with it."""
from __future__ import annotations

import numpy as np

from mathula_tv import draw_defects as dd

RATE = 24000


def _tone(seconds: float, freq: float = 180.0) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _audio(hole_s: float) -> np.ndarray:
    return np.concatenate([_tone(1.0), np.zeros(int(hole_s * RATE), dtype=np.float32), _tone(1.0)])


def test_a_hole_inside_a_word_is_cut_to_a_closure_and_the_marks_after_it_move_back():
    audio = _audio(0.25)
    words = [{"text": "ngesikhathi", "start": 0.0, "end": 2.25}, {"text": "kwaphuma", "start": 2.4, "end": 3.0}]
    marks = [{"text": "x", "start": 0.0, "end": 3.0}]
    assert [d["kind"] for d in dd.check_words(audio, RATE, [{"text": w["text"], "start_s": w["start"], "end_s": w["end"]} for w in words]) if d["kind"] != "splice_gap"] == ["hole_in_word"]
    out, closed = dd.close_word_holes(audio, RATE, words, [words, marks])
    assert 0.15 < closed < 0.25                                       # the hole is now about HOLE_KEEP_S
    assert abs((len(audio) - len(out)) / RATE - closed) < 0.002
    assert abs(words[1]["start"] - (2.4 - closed)) < 0.011            # a word after the hole moves by what was cut
    assert abs(words[0]["end"] - (2.25 - closed)) < 0.011             # the word the hole was in is shorter by it
    assert abs(marks[0]["end"] - (3.0 - closed)) < 0.011
    again = dd.check_words(out, RATE, [{"text": w["text"], "start_s": w["start"], "end_s": w["end"]} for w in words])
    assert not [d for d in again if d["kind"] == "hole_in_word"]


def test_a_pause_between_two_words_and_a_short_closure_are_left_alone():
    audio = _audio(0.25)
    between = [{"text": "ngesikhathi", "start": 0.0, "end": 1.05}, {"text": "kwaphuma", "start": 1.2, "end": 2.25}]
    out, closed = dd.close_word_holes(audio, RATE, between, [between])
    assert closed == 0.0 and len(out) == len(audio)
    short = _audio(0.08)
    one = [{"text": "ngesikhathi", "start": 0.0, "end": 2.08}]
    out, closed = dd.close_word_holes(short, RATE, one, [one])
    assert closed == 0.0 and len(out) == len(short)


def test_two_holes_in_one_span_are_both_closed_with_true_times():
    audio = np.concatenate([_tone(0.8), np.zeros(int(0.2 * RATE), dtype=np.float32), _tone(0.8), np.zeros(int(0.2 * RATE), dtype=np.float32), _tone(0.8)])
    words = [{"text": "isidumbu", "start": 0.0, "end": 2.8}, {"text": "kakhulu", "start": 2.9, "end": 3.4}]
    out, closed = dd.close_word_holes(audio, RATE, words, [words])
    assert 0.2 < closed < 0.4
    assert abs(words[1]["start"] - (2.9 - closed)) < 0.02
