from __future__ import annotations

import numpy as np

from mathula_tv import draw_defects as dd

RATE = 16000


def _speech(seconds: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (0.3 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t)) + 0.02 * rng.standard_normal(len(t))).astype(np.float32)


def _unit(stretched: bool, hole: bool):
    """Eight three-syllable words of 0.36 s with 0.1 s between them; the fourth takes 1.2 s when stretched and has a 0.3 s hole when asked."""
    rng = np.random.default_rng(1)
    audio, words, t = [], [], 0.0
    for i in range(8):
        length = 1.2 if (stretched and i == 3) else 0.36
        piece = _speech(length, rng)
        if hole and i == 3:
            a = int(0.4 * RATE)
            piece[a:a + int(0.3 * RATE)] = 0.001 * rng.standard_normal(int(0.3 * RATE)).astype(np.float32)
        audio.append(piece)
        words.append({"text": "cabanga", "start_s": t, "end_s": t + length, "span": 0})        # three vowels: three syllables
        t += length
        audio.append(np.zeros(int(0.1 * RATE), dtype=np.float32) + 0.001 * rng.standard_normal(int(0.1 * RATE)).astype(np.float32))
        t += 0.1
    return np.concatenate(audio), words


def test_a_clean_unit_has_no_defects():
    audio, words = _unit(False, False)
    assert dd.check_words(audio, RATE, words) == []


def test_a_word_far_slower_than_its_neighbours_is_stretched():
    audio, words = _unit(True, False)
    found = dd.check_words(audio, RATE, words, offset_s=10.0)
    assert [d["kind"] for d in found] == ["stretched_word"]
    assert found[0]["syllables"] == 3 and found[0]["seconds"] == 1.2 and found[0]["at_s"] == round(10.0 + 3 * 0.46, 2)


def test_quiet_inside_a_word_is_a_hole_but_the_pause_beside_it_is_not():
    audio, words = _unit(True, True)
    found = {d["kind"]: d for d in dd.check_words(audio, RATE, words)}
    assert set(found) == {"stretched_word", "hole_in_word"}
    assert 0.25 <= found["hole_in_word"]["seconds"] <= 0.35
    assert dd.lines(list(found.values()))[0].startswith("1.")


def test_syllables_are_zulu_vowels_and_acronyms_are_spelled():
    assert dd.zulu_syllables("ocabangelwayo,") == 6
    assert dd.zulu_syllables("EFF") == 3 and dd.zulu_syllables("W") == 3
    assert dd.zulu_syllables("...") == 0
    assert dd.zulu_syllables("njenge-ANC") == 5 and dd.zulu_syllables("we-EFF,") == 4 and dd.zulu_syllables("ne-ActionSA.") == 5       # a prefix and the letter names of an acronym; ActionSA is a word and a pair of letters


def test_two_words_joined_by_a_dash_are_not_one_stretched_word_with_a_hole():
    audio, words = _unit(True, True)
    words[3]["text"] = "wethu—ifaka"
    assert dd.check_words(audio, RATE, words) == []


def test_a_draw_much_longer_than_the_fastest_of_the_same_text_is_slow():
    found = dd.slow_draws({0: 10.80, 1: 9.89, 2: 9.94, 3: 11.15})
    assert [d["draw"] for d in found] == [3] and found[0]["times_fastest"] == 1.13
    assert "draw 3 takes 11.15 s" in dd.lines(found)[0]
    assert dd.slow_draws({0: 10.0}) == [] and dd.slow_draws({0: 10.0, 1: 10.5}) == []


def test_a_stretch_far_faster_than_the_speakers_english_is_rushed_and_one_at_their_pace_is_not():
    english = [{"text": "sentence", "start_s": 0.2 + i * 0.45} for i in range(10)]                # ten two-syllable words in 5 s
    slow = [{"text": "inja", "start_s": 0.2 + i * 0.45} for i in range(10)]                        # ten two-syllable words in 5 s: her own pace
    quick = [{"text": "inja", "start_s": 0.2 + i * 0.16} for i in range(30)]                      # thirty in 5 s: three times it
    assert dd.rushed_stretches(slow, english, 5.0) == []
    found = dd.rushed_stretches(quick, english, 5.0, offset_s=100.0)
    assert [d["kind"] for d in found] == ["rushed_stretch"] and found[0]["at_s"] == 100.0 and found[0]["times_english"] == 3.0
    assert "rushed" in dd.lines(found)[0]


def test_a_spelled_acronym_run_together_is_flagged_but_one_said_letter_by_letter_is_not():
    audio, words = _unit(False, False)
    rushed = [dict(w) for w in words]
    rushed[3] = {**rushed[3], "text": "u-MEC", "end_s": rushed[3]["start_s"] + 0.2}              # four syllables (u and three letters) in 0.2 s: 0.05 s each against the unit's 0.12
    found = dd.check_words(audio, RATE, rushed)
    assert [d["kind"] for d in found] == ["rushed_acronym"] and found[0]["word"] == "u-MEC"
    said = [dict(w) for w in words]
    said[3] = {**said[3], "text": "u-MEC", "end_s": said[3]["start_s"] + 0.5}                      # 0.125 s a letter: said as letters
    assert dd.check_words(audio, RATE, said) == []
    assert "run together" in dd.lines(found)[0]


def test_a_run_of_exact_zeros_inside_speech_is_a_splice_gap_but_padding_and_noise_floor_are_not():
    # job 498abe36 0:47: a name mixed in where the voice has no pause cut "esihlanganisa" mid-vowel and left 7 ms of exact zeros before "i-ActionSA"
    rate = 24000
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(rate * 3) * 0.02).astype(np.float32)               # speech-like noise with a floor: never exactly zero
    words = [{"text": "esihlanganisa", "start_s": 0.4, "end_s": 1.4, "span": 3}, {"text": "i-ActionSA", "start_s": 1.45, "end_s": 2.4, "span": 3}, {"text": "kanye", "start_s": 2.45, "end_s": 2.8, "span": 3}]
    assert [d for d in dd.check_words(audio, rate, words) if d["kind"] == "splice_gap"] == []
    spliced = audio.copy()
    spliced[int(1.40 * rate): int(1.407 * rate)] = 0.0
    found = [d for d in dd.check_words(spliced, rate, words) if d["kind"] == "splice_gap"]
    assert len(found) == 1 and found[0]["word"] == "esihlanganisa" and abs(found[0]["at_s"] - 1.40) < 0.01 and found[0]["span"] == 3
    padded = audio.copy()
    padded[: int(0.1 * rate)] = 0.0                                                   # the padding of a unit or a take, at its edge
    padded[-int(0.1 * rate):] = 0.0
    assert [d for d in dd.check_words(padded, rate, words) if d["kind"] == "splice_gap"] == []
    short = audio.copy()
    short[int(1.40 * rate): int(1.4005 * rate)] = 0.0                                 # 0.5 ms: a zero crossing region, not a join
    assert [d for d in dd.check_words(short, rate, words) if d["kind"] == "splice_gap"] == []


def test_a_long_silence_between_two_words_of_one_sentence_is_the_speech_breaking():
    import numpy as np

    from mathula_tv import draw_defects as dd

    audio = np.zeros(16000 * 8, dtype="float32") + 0.01
    words = [{"text": "ngesonto", "start_s": 0.0, "end_s": 0.5, "span": 4}, {"text": "eledlule,", "start_s": 0.55, "end_s": 1.1, "span": 4},
             {"text": "aphothula", "start_s": 2.8, "end_s": 3.3, "span": 4}, {"text": "isivumelwano.", "start_s": 3.35, "end_s": 4.0, "span": 4},
             {"text": "Futhi", "start_s": 5.5, "end_s": 5.8, "span": 4}]       # the gap after the full stop is a pause between sentences, not a break
    found = [d for d in dd.check_words(audio, 16000, words) if d["kind"] == "long_gap_in_sentence"]
    assert [(d["word"], d["seconds"]) for d in found] == [("eledlule,", 1.7)]
    assert "speech breaks" in dd.lines(found)[0]


def test_a_figure_said_in_english_words_is_not_stretched_and_has_no_hole():
    audio, words = _unit(True, True)
    words[3]["text"] = "ka-twenty-twenty-nine,"
    assert dd.is_figure_word("no-twenty-thirty-one.") and not dd.is_figure_word("cabanga")
    assert dd.check_words(audio, RATE, words) == []


def test_a_doubled_syllable_that_goes_by_too_fast_is_flagged_as_swallowed_and_a_normal_one_is_not():
    # job e323ddc4: "ukukugxeka" (u-ku-ku-gxe-ka) took 0.12 s a syllable in a unit whose median was 0.15 and the listener heard "ukugxeka"; its neighbours with a doubled syllable ran 1.2-1.4 times the median
    def unit(seconds: float):
        words = [{"text": "cabanga", "start_s": 0.5 * i, "end_s": 0.5 * i + 0.45, "span": 0} for i in range(6)]          # three syllables in 0.45 s: 0.15 s each
        words.append({"text": "ukukugxeka", "start_s": 3.0, "end_s": 3.0 + seconds, "span": 0})
        return np.zeros(int(5 * RATE), dtype=np.float32), words

    audio, words = unit(0.60)                       # 0.12 s a syllable: one of five gone
    found = [d for d in dd.check_words(audio, RATE, words) if d["kind"] == "swallowed_syllable"]
    assert [d["word"] for d in found] == ["ukukugxeka"]
    assert "swallowed" in dd.lines(found)[0]
    audio, words = unit(0.75)                       # 0.15 s a syllable: said in full
    assert not [d for d in dd.check_words(audio, RATE, words) if d["kind"] == "swallowed_syllable"]
    audio, words = unit(0.60)
    words[-1]["text"] = "ukulandela"                 # fast, but no syllable said twice in a row: not this check's
    assert not [d for d in dd.check_words(audio, RATE, words) if d["kind"] == "swallowed_syllable"]


def test_units_that_run_into_the_next_one_are_listed_from_the_audio_as_placed():
    units = [{"index": 0, "start_s": 0.0, "end_s": 5.0}, {"index": 1, "start_s": 4.3, "end_s": 9.0}, {"index": 2, "start_s": 9.02, "end_s": 12.0}, {"index": 3, "start_s": 12.5, "end_s": 14.0}]
    found = dd.unit_overlaps(units)
    assert found == [{"kind": "units_overlap", "at_s": 4.3, "seconds": 0.7, "unit": 1}]          # 9.0 -> 9.02 is a join (the studio leaves 0.02 s), 12.0 -> 12.5 a gap
    assert "0.70 s into the one after it" in dd.lines(found)[0] and dd.unit_overlaps([]) == []
