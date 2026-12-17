"""The audio's own silences correct the word times a recogniser gives across a pause (job e323ddc4, "But" 14.54-15.26 s with the speaker silent from 14.7 to 15.4)."""
import numpy as np
import pytest

from mathula_tv import mouth_map


def _same(a, b):
    return all(a[k] == b[k] for k in b)          # a refined word keeps every key it came with (and the recogniser's own raw_start / raw_end)

RATE = 16000


def _speech(*runs, total=6.0):
    t = np.arange(int(total * RATE)) / RATE
    audio = (0.0005 * np.sin(2 * np.pi * 50 * t)).astype("float32")          # the room
    for a, b in runs:
        i, j = int(a * RATE), int(b * RATE)
        audio[i:j] += (0.2 * np.sin(2 * np.pi * 220 * t[i:j])).astype("float32")
    return audio


def test_silences_between_sound_runs_only():
    audio = _speech((0.5, 1.5), (1.55, 2.0), (3.0, 4.0))          # a 0.05 s dip is a consonant, 1 s is a pause
    assert mouth_map.silences(audio, RATE) == [(2.0 + 0.0, 3.0)] or [(round(a, 1), round(b, 1)) for a, b in mouth_map.silences(audio, RATE)] == [(2.0, 3.0)]


def test_a_word_that_spans_a_pause_is_cut_back_to_its_sound():
    quiet = [(14.68, 15.54)]
    words = [{"text": "But", "start": 14.54, "end": 15.26}, {"text": "that", "start": 15.26, "end": 15.74}, {"text": "was", "start": 15.74, "end": 15.88}]
    out = mouth_map.refine_words(words, quiet)
    assert (out[0]["start"], out[0]["end"]) == (14.54, 14.68) and out[0]["refined"]
    assert (out[1]["start"], out[1]["end"]) == (15.54, 15.74) and out[1]["refined"]
    assert _same(out[2], words[2])
    assert words[0]["end"] == 15.26          # the input is untouched


def test_a_word_wholly_inside_a_silence_is_left_alone():
    words = [{"text": "um", "start": 1.0, "end": 1.2}]
    assert _same(mouth_map.refine_words(words, [(0.5, 2.0)])[0], words[0])


def test_a_word_wholly_inside_a_silence_goes_to_the_sound_no_word_covers():
    """job e323ddc4: "with" timed at 64.76-65.46 s inside a silence from 64.5 to 65.8 s; the sound is the short run at 64.2 s."""
    quiet = [(64.5, 65.8)]
    runs = [(62.6, 63.4), (64.2, 64.5), (65.8, 69.5)]
    words = [{"text": "say", "start": 62.86, "end": 63.06}, {"text": "with", "start": 64.76, "end": 65.46}, {"text": "that", "start": 65.8, "end": 66.16}]
    out = mouth_map.refine_words(words, quiet, runs)
    assert (out[1]["start"], out[1]["end"]) == (64.2, 64.5) and out[1]["refined"]
    assert _same(out[0], words[0]) and _same(out[2], words[2])
    assert mouth_map.refine_words(words, quiet)[1]['start'] == words[1]['start']          # without the runs nothing is guessed


def test_held_inside_counts_the_silences_in_the_window_but_not_those_at_its_edges():
    quiet = [(10.0, 10.3), (11.0, 11.8), (13.0, 14.6), (19.5, 21.0)]
    assert mouth_map.held_inside(quiet, 10.5, 20.0) == pytest.approx(0.8 + 1.6)          # a 0.3 s stall is not a hold; the last runs to the window's edge
    assert mouth_map.held_inside([], 0.0, 5.0) == 0.0


def test_refined_words_keep_the_recognisers_own_times():
    words = [{"start": 10.0, "end": 11.0, "text": "But"}]
    out = mouth_map.refine_words(words, [(10.5, 11.5)])
    assert out[0]["end"] == pytest.approx(10.5) and out[0]["raw_end"] == 11.0 and out[0]["raw_start"] == 10.0
