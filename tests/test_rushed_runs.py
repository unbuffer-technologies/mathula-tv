from mathula_tv import speech_density as sd


def _run(words, start, per_word, hold_after=0.0):
    out, t = [], start
    for text in words:
        out.append({"text": text, "start_s": t, "end_s": t + per_word})
        t += per_word
    return out, t + hold_after


def test_a_stretch_between_two_holds_that_is_hurried_is_named_even_when_the_sentence_average_is_fine():
    # two runs of 12 syllables at 8 a second with a 1 s hold between them: the sentence averages 6.0 (under the dense margin), each run is hurried
    first, t = _run(["abababab"] * 3, 0.0, 0.5, 1.0)
    second, _ = _run(["abababab"] * 2 + ["abababab."], t, 0.5)
    found = sd.rushed_runs(first + second, 5.8)
    assert len(found) == 2 and all(r["syllables_per_s"] >= 6.4 for r in found)
    assert sd.dense_sentences(first + second, 5.8) == []


def test_a_run_said_at_the_ceiling_or_a_short_phrase_is_left_alone():
    steady, _ = _run(["abababab"] * 3, 0.0, 0.8)
    quick_phrase, _ = _run(["aba", "ba"], 0.0, 0.1)
    assert sd.rushed_runs(steady, 5.8) == [] and sd.rushed_runs(quick_phrase, 5.8) == []


def test_density_is_read_over_the_voiced_sound_not_the_window():
    import numpy as np

    rate = 16000
    t = np.arange(int(rate * 4.0)) / rate
    audio = 0.3 * np.sin(2 * np.pi * 180 * t)
    audio[int(1.0 * rate): int(2.0 * rate)] = 0.0004          # a one-second hold in the middle: the window counts it, the voiced sound does not
    words = [{"text": "abababab", "start_s": 0.0, "end_s": 0.5}, {"text": "abababab", "start_s": 0.5, "end_s": 1.0}, {"text": "abababab", "start_s": 2.0, "end_s": 2.5},
             {"text": "abababab.", "start_s": 2.5, "end_s": 3.0}]          # 16 syllables
    found = sd.voiced_dense(words, audio, rate, 5.8)
    sentence = [r for r in found if r["kind"] == "sentence"][0]
    assert sentence["window_syllables_per_s"] == 5.3 and sentence["syllables_per_s"] >= 7.5


def test_density_against_the_baseline_is_read_over_the_words_own_time():
    # 16 syllables: 8 s of window with a long hold (2 syllables a second over the clock), the words themselves 2 s (8 a second): over the baseline
    words = [{"text": "abababab", "start_s": 0.0, "end_s": 0.5}, {"text": "abababab", "start_s": 0.5, "end_s": 1.0}, {"text": "abababab", "start_s": 6.0, "end_s": 6.5},
             {"text": "abababab.", "start_s": 6.5, "end_s": 7.0}]
    found = sd.word_time_dense(words)
    assert [r["kind"] for r in found][0] == "sentence" and found[0]["syllables_per_s"] == 8.0 and found[0]["window_syllables_per_s"] < 3
    slow = [{"text": "abababab", "start_s": i * 0.7, "end_s": i * 0.7 + 0.7} for i in range(3)] + [{"text": "abababab.", "start_s": 2.1, "end_s": 2.8}]
    assert sd.word_time_dense(slow) == []
