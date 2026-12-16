from mathula_tv import speaker_pacing as sp


def _words(texts, gap, each=0.3, start=0.0):
    out, t = [], start
    for text in texts:
        out.append({"start": t, "end": t + each, "text": text})
        t += each + gap
    return out


def test_a_speaker_who_does_not_pause_and_one_who_pauses_at_every_second_word_read_differently():
    flowing = sp.profile(_words(["we", "went", "into", "the", "meeting", "and", "asked", "her", "about", "it"] * 3, 0.02))
    broken = sp.profile(_words(["we", "went"] * 15, 0.4))
    assert flowing["pauses"] == 0 and flowing["pauses_per_speech_minute"] == 0
    assert broken["pauses_per_speech_minute"] > 90 and broken["pause_median_s"] == 0.4


def test_a_dragged_word_is_named():
    ws = _words(["so", "we", "talked", "about", "it", "today"], 0.05)
    ws[1]["end"] = ws[1]["start"] + 0.9
    assert sp.profile(ws)["dragged_words"] == ["we"]


def test_the_comparison_names_both_sides():
    line = sp.compare(sp.profile(_words(["a"] * 12, 0.02)), sp.profile(_words(["b"] * 12, 0.5)), "Commissioner")
    assert line.startswith("Commissioner: English 0.0 pauses per minute of speech") and "Zulu " in line


def test_too_few_words_is_said():
    assert sp.profile(_words(["a", "b"], 0.1)) == {"words": 2}
    assert "not enough" in sp.compare({"words": 2}, {"words": 2}, "x")


def test_pauses_are_read_from_the_audio_and_counted_per_sixty_seconds_of_speech():
    import numpy as np

    rate = 16000
    t = np.arange(rate * 20) / rate
    voice = 0.3 * np.sin(2 * np.pi * 180 * t)
    audio = voice.copy()
    audio[int(5 * rate): int(5.5 * rate)] = 0.0005          # a half-second pause
    audio[int(12 * rate): int(12.1 * rate)] = 0.0005          # a tenth of a second: a breath, not a pause
    found = sp.audio_profile(audio, rate, [(0.0, 20.0)], syllables=100)
    assert found["pauses"] == 1 and found["pauses_per_speech_minute"] == 3.0 and found["pause_longest_s"] == 0.5
    assert found["pauses_per_100_syllables"] == 1.0
