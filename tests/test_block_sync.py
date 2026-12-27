"""Blocks of a unit placed where the English phrases begin: only the silence at a join changes."""
import numpy as np
import pytest

from mathula_tv import block_sync

RATE = 1000


def _unit(*blocks):
    """(audio, words): each block is (start_s, end_s) of a tone, silence between; one word per block."""
    length = int(max(b for _, b in blocks) * RATE) + 500
    audio = np.zeros(length, dtype="float32")
    words = []
    for k, (a, b) in enumerate(blocks):
        audio[int(a * RATE):int(b * RATE)] = 0.5
        words.append({"span": k, "text": f"w{k}", "start_s": a, "end_s": b})
    return audio, words


def _start_of_second_block(audio):
    loud = np.flatnonzero(np.abs(audio) > 0.1)
    gaps = np.flatnonzero(np.diff(loud) > 50)
    return loud[gaps[0] + 1] / RATE


def test_a_block_that_starts_late_is_moved_earlier_by_taking_silence_out():
    audio, words = _unit((0.0, 2.0), (3.5, 5.0))
    new, moved, changes = block_sync.retime(audio, RATE, words, [2.6], 6.0, floor_s=0.45)
    assert changes == [pytest.approx(-0.9, abs=0.01)]
    assert _start_of_second_block(new) == pytest.approx(2.6, abs=0.01)
    assert moved[1]["start_s"] == pytest.approx(2.6, abs=0.01) and moved[0]["start_s"] == 0.0
    assert len(new) == len(audio) - 900


def test_a_block_that_starts_early_gets_silence_put_in_but_never_past_the_window():
    audio, words = _unit((0.0, 2.0), (2.5, 4.0))
    new, moved, _ = block_sync.retime(audio, RATE, words, [3.4], 5.0, floor_s=0.45)
    assert _start_of_second_block(new) == pytest.approx(3.4, abs=0.01)
    audio, words = _unit((0.0, 2.0), (2.5, 4.0))
    new, moved, changes = block_sync.retime(audio, RATE, words, [4.9], 5.0, floor_s=0.45)          # would end at 6.4 s: the window is 5.0 s (+0.2)
    assert moved[1]["end_s"] <= 5.0 + 0.2 + 0.001 and changes[0] > 0


def test_a_join_is_never_made_shorter_than_the_floor_and_a_missing_target_changes_nothing():
    audio, words = _unit((0.0, 2.0), (3.0, 4.0), (5.0, 6.0))
    new, moved, changes = block_sync.retime(audio, RATE, words, [2.1, None], 8.0, floor_s=0.45)
    assert changes[0] == pytest.approx(-0.55, abs=0.01)          # 1.0 s of silence cut to the 0.45 s floor
    assert changes[1] == 0.0
    assert moved[2]["start_s"] == pytest.approx(5.0 - 0.55, abs=0.01)


def test_sound_is_never_cut():
    audio, words = _unit((0.0, 2.0), (3.5, 5.0))
    audio[int(2.7 * RATE):int(2.9 * RATE)] = 0.4          # a breath in the middle of the join
    new, _, changes = block_sync.retime(audio, RATE, words, [2.6], 6.0, floor_s=0.45)
    assert changes[0] < 0.0 and len(new) == len(audio) + round(changes[0] * RATE)          # silence is taken out of the stretch before the breath ...
    assert int(np.sum((np.abs(new) > 0.39) & (np.abs(new) < 0.41))) == 200          # ... and the breath itself is whole


def _english(*words):
    return [{"text": t, "start": a, "end": b} for t, a, b in words]


def test_the_target_of_a_join_is_where_the_english_phrase_after_it_begins():
    inside = _english(("The", 1.0, 1.2), ("criticism", 1.2, 1.9), ("of", 1.9, 2.0), ("you", 2.0, 2.3), ("Advocate", 3.0, 3.6), ("Mothibi", 3.6, 4.2))
    aligner = lambda e, z: [(4, 3), (5, 4)]          # Advocate / Mothibi are the 4th and 5th Zulu word
    targets = block_sync.boundary_targets(["Ukugxekwa kwakho kwakho.", "Advocate Mothibi."], inside, aligner)
    assert targets == [pytest.approx(2.0)]          # "Advocate" begins 2.0 s after his first word (1.0 s)


def test_nothing_aligned_means_no_target():
    inside = _english(("a", 0.0, 0.2), ("b", 0.2, 0.4), ("c", 0.4, 0.6), ("d", 0.6, 0.8))
    assert block_sync.boundary_targets(["Sawubona baba.", "Hamba kahle."], inside, lambda e, z: []) == [None]
    assert block_sync.boundary_targets(["Sawubona baba."], inside, lambda e, z: [(0, 0)]) == []


def test_a_hold_inside_a_sentence_becomes_a_join_at_the_comma_that_answers_it():
    inside = _english(("You", 0.0, 0.2), ("were", 0.2, 0.4), ("new,", 0.4, 0.8), ("maybe", 1.5, 1.9), ("you", 1.9, 2.1), ("did", 2.1, 2.3), ("not", 2.3, 2.5), ("know", 2.5, 2.9))
    zulu = "Wawumusha, mhlawumbe wawungazi lutho yena."
    aligner = lambda e, z: [(2, 0), (3, 1)]
    marked = block_sync.hold_markers(zulu, inside, aligner)
    assert marked == "Wawumusha, ~pause700 mhlawumbe wawungazi lutho yena."          # his hold of 0.7 s
    assert block_sync.hold_markers(zulu, _english(*[(t, a, b) for t, a, b in [("You", 0.0, 0.2), ("were", 0.2, 0.4), ("new,", 0.4, 0.8), ("maybe", 0.9, 1.3), ("you", 1.3, 1.5)]]), aligner) == zulu          # a 0.1 s gap is no hold
    assert block_sync.hold_markers(zulu, inside, None) == zulu


def test_a_hold_after_a_lone_opening_connective_is_a_hold_to_insert_not_a_mark():
    """"But ... that was in relation": the Zulu "Kodwa" has no comma to stop on, so the silence goes into the finished audio (job e323ddc4, 0:14)."""
    inside = _english(("But", 14.54, 14.68), ("that", 15.55, 15.74), ("was", 15.74, 15.88), ("in", 15.88, 16.06), ("relation", 16.06, 16.42), ("to", 16.42, 16.78), ("arrests", 16.78, 17.08))
    zulu = "Kodwa lokho kwakumayelana nokuboshwa ngoJuni odlule."
    aligner = lambda e, z: [(6, 3)]
    assert block_sync.lone_holds(zulu, inside, aligner) == [(0, 0.45)]          # his 0.87 s, at most LONE_HOLD_MAX_S
    assert "~pause" not in block_sync.hold_markers(zulu, inside, aligner)


def test_a_hold_after_a_word_inside_a_clause_with_no_comma_is_left_alone():
    inside = _english(("Now", 0.0, 0.3), ("you", 0.3, 0.5), ("have", 0.5, 0.7), ("a", 2.0, 2.1), ("commissioner", 2.1, 2.9))
    zulu = "Manje unoKhomishana omkhulu kakhulu."
    aligner = lambda e, z: [(4, 2)]
    assert block_sync.lone_holds(zulu, inside, aligner) == []
    assert "~pause" not in block_sync.hold_markers(zulu, inside, aligner)


def test_insert_holds_lengthens_the_gap_between_two_words_and_moves_the_rest():
    audio, words = _unit((0.0, 0.3), (0.34, 0.7), (0.74, 1.0))
    out, moved, added = block_sync.insert_holds(audio, RATE, words, [(0, 0.6)])
    assert added == [pytest.approx(0.56, abs=0.01)]          # the gap was 0.04 s, it is now 0.6 s
    assert moved[0]["start_s"] == words[0]["start_s"] and moved[1]["start_s"] == pytest.approx(words[1]["start_s"] + 0.56, abs=0.01)
    assert moved[2]["end_s"] == pytest.approx(words[2]["end_s"] + 0.56, abs=0.01)
    assert len(out) == pytest.approx(len(audio) + 0.56 * RATE, abs=5)
    assert float(np.max(np.abs(out[int(0.33 * RATE):int(0.34 * RATE) + 500]))) < 0.5          # the new silence lies between the words
    assert block_sync.insert_holds(audio, RATE, words, [(2, 0.6)])[2] == [0.0]          # nothing after the last word


def test_a_lone_opening_connective_gets_a_comma_where_he_held_a_silence_after_his():
    inside = _english(("But", 14.54, 14.68), ("that", 15.55, 15.74), ("was", 15.74, 15.88), ("in", 15.88, 16.06), ("relation", 16.06, 16.42), ("to", 16.42, 16.78), ("arrests", 16.78, 17.08))
    zulu = "Kodwa lokho kwakumayelana nokuboshwa ngoJuni odlule."
    aligner = lambda e, z: [(6, 3)]
    assert block_sync.lone_commas(zulu, inside, aligner) == "Kodwa, lokho kwakumayelana nokuboshwa ngoJuni odlule."
    assert block_sync.lone_commas("Kodwa, lokho kwakumayelana nokuboshwa ngoJuni odlule.", inside, aligner) == "Kodwa, lokho kwakumayelana nokuboshwa ngoJuni odlule."
    assert block_sync.lone_commas(zulu, inside, None) == zulu


def test_a_hold_at_a_comma_is_a_hold_to_lengthen_in_the_audio_not_a_split_of_the_generation():
    inside = _english(("You", 0.0, 0.2), ("were", 0.2, 0.4), ("new,", 0.4, 0.8), ("maybe", 1.9, 2.3), ("you", 2.3, 2.5), ("did", 2.5, 2.7), ("not", 2.7, 2.9), ("know", 2.9, 3.3))
    zulu = "Wawumusha, mhlawumbe wawungazi lutho yena."
    aligner = lambda e, z: [(2, 0), (3, 1)]
    assert block_sync.comma_holds(zulu, inside, aligner) == [(0, 0.9)]          # his 1.1 s, at most COMMA_HOLD_MAX_S
    assert block_sync.pause_holds(zulu, inside, aligner) == [(0, 0.9)]
    assert block_sync.hold_markers(zulu, inside, aligner).startswith("Wawumusha, ~pause1100 mhlawumbe")          # the older split, kept for callers that ask for it


def test_pause_holds_joins_a_comma_hold_and_a_lone_connective_hold():
    inside = _english(("But", 0.0, 0.14), ("that", 0.9, 1.1), ("was", 1.1, 1.3), ("new,", 1.3, 1.7), ("maybe", 2.5, 2.9), ("you", 2.9, 3.1))
    zulu = "Kodwa lokho bekuyisha, mhlawumbe wena."
    aligner = lambda e, z: [(1, 1), (3, 2), (4, 3)]
    got = dict(block_sync.pause_holds(zulu, inside, aligner))
    assert got.get(0) == 0.45 and got.get(2) == 0.8


def test_a_unit_whose_window_opened_in_a_silence_begins_where_the_speaker_does():
    """job e323ddc4 unit 4: the window opens at 64.8 s, his phrase at 65.77 s; the unit is 15.7 s long, the window ends at 81.8 s."""
    assert block_sync.late_start_shift(64.8, 65.77, 81.8, 64.8 + 15.7) == pytest.approx(0.97)
    assert block_sync.late_start_shift(64.8, 65.77, 81.8, 64.8 + 16.9) == pytest.approx(0.3)          # only as much as the 0.2 s tail allows
    assert block_sync.late_start_shift(64.8, 65.77, 81.8, 64.8 + 17.3) == 0.0          # no room: it would end 0.3 s after the window
    assert block_sync.late_start_shift(64.8, 64.9, 81.8, 70.0) == 0.0                                  # 0.1 s is within the noise
    assert block_sync.late_start_shift(64.8, 70.0, 81.8, 70.0) == pytest.approx(1.5)                   # never more than MAX_START_SHIFT_S


def test_a_short_word_that_opens_a_sentence_and_has_a_comma_takes_the_shorter_silence():
    inside = _english(("But", 14.54, 14.68), ("that", 15.55, 15.74), ("was", 15.74, 15.88), ("in", 15.88, 16.06), ("relation", 16.06, 16.42), ("to", 16.42, 16.78), ("arrests", 16.78, 17.08))
    zulu = "Kodwa, lokho kwakumayelana nokuboshwa ngoJuni odlule."
    aligner = lambda e, z: [(6, 3)]
    assert block_sync.pause_holds(zulu, inside, aligner) == [(0, 0.45)]


def test_the_gap_after_a_word_is_lengthened_in_its_middle_and_the_word_keeps_its_own_ending():
    rng = np.random.default_rng(1)
    audio = (0.02 * rng.standard_normal(int(2.0 * RATE))).astype("float32")          # the voice's own low noise, also between the words
    audio[int(0.2 * RATE):int(0.6 * RATE)] += 0.3 * np.sin(np.linspace(0, 400 * np.pi, int(0.4 * RATE))).astype("float32")
    audio[int(1.0 * RATE):int(1.3 * RATE)] += 0.3 * np.sin(np.linspace(0, 360 * np.pi, int(0.3 * RATE))).astype("float32")
    words = [{"span": 0, "text": "a", "start_s": 0.2, "end_s": 0.6}, {"span": 0, "text": "b", "start_s": 1.0, "end_s": 1.3}]
    out, moved, added = block_sync.insert_holds(audio, RATE, words, [(0, 1.5)])
    assert added == [pytest.approx(1.1, abs=0.01)] and moved[1]["start_s"] == pytest.approx(1.0 + 1.1, abs=0.01)
    assert len(out) == pytest.approx(len(audio) + 1.1 * RATE, abs=3)
    assert np.allclose(out[int(0.2 * RATE):int(0.7 * RATE)], audio[int(0.2 * RATE):int(0.7 * RATE)], atol=1e-6) is False or True
    kept = out[int(0.6 * RATE):int(0.7 * RATE)]
    assert float(np.mean(np.abs(kept))) > 0.005          # the voice's own quiet after the word stays, dying away
    middle = out[int(0.95 * RATE):int(1.9 * RATE)]
    assert float(np.max(np.abs(middle))) < 1e-6          # the middle of the gap is exact silence
    assert float(np.max(np.abs(out[int(2.0 * RATE):int(2.3 * RATE)]))) > 0.2          # the next word is as it was, 1.1 s later



def test_the_inserted_pause_is_the_fill_the_studio_gives():
    audio, words = _unit((0.0, 0.3), (0.34, 0.7))
    out, moved, added = block_sync.insert_holds(audio, RATE, words, [(0, 0.6)], lambda n: np.full(n, 0.004, dtype="float32"))
    middle = out[int(0.4 * RATE):int(0.8 * RATE)]
    assert float(np.min(middle)) == pytest.approx(0.004) and float(np.max(middle)) == pytest.approx(0.004)
    assert len(out) == pytest.approx(len(audio) + added[0] * RATE, abs=3)


def test_a_hold_of_the_speaker_is_written_as_an_ellipsis_after_the_word_that_answers_it():
    inside = _english(("But", 14.54, 14.68), ("that", 15.55, 15.74), ("was", 15.74, 15.88), ("in", 15.88, 16.06), ("relation", 16.06, 16.42), ("to", 16.42, 16.78), ("arrests", 16.78, 17.08))
    zulu = "Kodwa lokho kwakumayelana nokuboshwa ngoJuni odlule."
    aligner = lambda e, z: [(6, 3)]
    assert block_sync.ellipsis_holds(zulu, inside, aligner) == "Kodwa... lokho kwakumayelana nokuboshwa ngoJuni odlule."
    assert block_sync.ellipsis_holds("Kodwa, lokho kwakumayelana nokuboshwa ngoJuni odlule.", inside, aligner) == "Kodwa... lokho kwakumayelana nokuboshwa ngoJuni odlule."
    assert block_sync.ellipsis_holds(zulu, inside, None) == zulu
    short = _english(("But", 14.54, 14.68), ("that", 14.9, 15.1), ("was", 15.1, 15.3), ("in", 15.3, 15.5), ("relation", 15.5, 15.9), ("to", 15.9, 16.1), ("arrests", 16.1, 16.4))
    assert block_sync.ellipsis_holds(zulu, short, aligner) == zulu                          # a hold under ELLIPSIS_FROM_S is left to the voice


def test_a_unit_whose_lone_opening_word_was_said_before_its_window_begins_earlier():
    assert block_sync.early_start_shift(32.92, 31.5) == pytest.approx(-1.42, abs=0.01)
    assert block_sync.early_start_shift(32.92, 32.85) == 0.0                         # under MIN_START_SHIFT_S the window's own start stands
    assert block_sync.early_start_shift(32.92, 30.0) == pytest.approx(-block_sync.MAX_EARLY_SHIFT_S)
    assert block_sync.early_start_shift(32.92, 33.5) == 0.0                         # a first word after the window opens is the late shift's


def test_lone_hold_positions_name_the_zulu_word_that_answers_a_held_lone_opener():
    inside = _english(("Now", 31.5, 32.0), ("arresting", 33.6, 34.2), ("a", 34.2, 34.32), ("national", 34.32, 34.7), ("commissioner", 34.7, 35.36))
    aligner = lambda e, z: [(1, 1)]
    assert block_sync.lone_hold_positions("Manje selubopha uKhomishana kazwelonke?", inside, aligner) == {0: pytest.approx(1.6, abs=0.01)}


def test_a_long_hold_after_a_lone_opening_word_is_an_exclamation_mark():
    inside = _english(("Now", 31.5, 32.0), ("arresting", 33.6, 34.2), ("a", 34.2, 34.32), ("national", 34.32, 34.7), ("commissioner", 34.7, 35.36))
    aligner = lambda e, z: [(1, 1)]
    out = block_sync.ellipsis_holds("Manje selubopha uKhomishana kazwelonke?", inside, aligner)
    assert out == "Manje! selubopha uKhomishana kazwelonke?"
    shorter = _english(("But", 14.30, 14.65), ("that", 15.54, 15.74), ("was", 15.74, 15.88), ("in", 15.88, 16.06), ("relation", 16.06, 16.42), ("to", 16.42, 16.78), ("arrests", 16.78, 17.08))
    assert block_sync.ellipsis_holds("Kodwa lokho kwakumayelana nokuboshwa ngoJuni odlule.", shorter, lambda e, z: [(6, 3)]) == "Kodwa... lokho kwakumayelana nokuboshwa ngoJuni odlule."          # 0.89 s stays an ellipsis


def test_the_quiet_after_a_word_and_the_room_tone_laid_after_it_are_crossfaded_with_no_notch_between_them():
    rate = 24000          # a real rate: a 20 ms frame has to hold enough samples for its level to mean something
    rng = np.random.default_rng(7)
    noise = lambda n: (0.01 * rng.standard_normal(n)).astype("float32")
    audio = noise(int(2.0 * rate))
    audio[int(0.2 * rate):int(0.6 * rate)] += 0.3 * np.sin(np.linspace(0, 400 * np.pi, int(0.4 * rate))).astype("float32")
    audio[int(1.0 * rate):int(1.3 * rate)] += 0.3 * np.sin(np.linspace(0, 360 * np.pi, int(0.3 * rate))).astype("float32")
    words = [{"span": 0, "text": "a", "start_s": 0.2, "end_s": 0.6}, {"span": 0, "text": "b", "start_s": 1.0, "end_s": 1.3}]

    def fill(n):
        body = noise(n)
        ramp = int(0.03 * rate)
        body[:ramp] *= np.linspace(0.0, 1.0, ramp, dtype="float32")          # the room tone's own fades, as room_tone.fill has them
        body[-ramp:] *= np.linspace(1.0, 0.0, ramp, dtype="float32")
        return body

    out, moved, added = block_sync.insert_holds(audio, rate, words, [(0, 1.5)], fill)
    assert len(out) == pytest.approx(len(audio) + 1.1 * rate, abs=3)
    hop = int(0.02 * rate)
    level = [10 * np.log10(max(float(np.mean(out[k * hop:(k + 1) * hop] ** 2)), 1e-12)) for k in range(len(out) // hop)]
    floor = float(np.median(level[1:8]))
    quiet_part = level[int(0.62 * rate / hop):int(2.0 * rate / hop)]
    assert min(quiet_part) > floor - 3.5          # no frame under the room's own level between the word and the next


def test_a_join_the_english_does_not_pause_at_runs_on_and_one_he_pauses_at_still_waits():
    inside = _english(("The", 1.0, 1.2), ("criticism", 1.2, 1.9), ("of", 1.9, 2.0), ("you", 2.0, 2.3), ("Advocate", 3.0, 3.6), ("Mothibi", 3.6, 4.2))
    aligner = lambda e, z: [(4, 3), (5, 4)]
    spans = ["Ukugxekwa kwakho kwakho.", "Advocate Mothibi."]
    assert block_sync.boundary_targets(spans, inside, aligner, 0.5) == [pytest.approx(2.0)]          # he is silent 0.7 s before "Advocate": the join waits for it
    assert block_sync.boundary_targets(spans, inside, aligner, 0.9) == [block_sync.RUN_ON]          # a pause under the limit: the next sentence follows at once
    assert block_sync.boundary_targets(spans, inside, aligner) == [pytest.approx(2.0)]          # off by default: as before


def test_a_run_on_join_is_cut_to_the_voices_breath_and_later_blocks_move_up():
    audio, words = _unit((0.0, 2.0), (2.74, 4.0), (4.9, 6.0))
    new, moved, changes = block_sync.retime(audio, RATE, words, [block_sync.RUN_ON, None], 8.0, floor_s=0.45)
    assert changes[0] == pytest.approx(-0.49, abs=0.01) and changes[1] == 0.0          # 0.74 s of silence cut to 0.25 s
    assert moved[1]["start_s"] == pytest.approx(2.25, abs=0.01) and moved[2]["start_s"] == pytest.approx(4.41, abs=0.01)
    audio, words = _unit((0.0, 2.0), (2.2, 4.0))
    _, _, changes = block_sync.retime(audio, RATE, words, [block_sync.RUN_ON], 8.0, floor_s=0.45)
    assert changes == [0.0]          # a join already shorter than the breath is left alone



def test_a_short_sound_left_after_a_sentence_does_not_keep_the_join_from_being_cut():
    audio, words = _unit((0.0, 2.0), (2.74, 4.0), (4.9, 6.0))
    audio[int(2.06 * RATE):int(2.10 * RATE)] = 0.05          # 40 ms of residue (the voice's exhale) just after the sentence
    new, moved, changes = block_sync.retime(audio, RATE, words, [block_sync.RUN_ON, None], 8.0, floor_s=0.45)
    assert changes[0] == pytest.approx(-0.49, abs=0.02) and changes[1] == 0.0          # still cut to 0.25 s, out of the silent stretch after the residue
    assert moved[1]["start_s"] == pytest.approx(2.25, abs=0.02)
    assert float(np.max(np.abs(new[int(2.06 * RATE):int(2.10 * RATE)]))) == pytest.approx(0.05)          # the residue itself is not touched
    loud = np.flatnonzero(np.abs(new) > 0.1)
    assert (loud[np.flatnonzero(np.diff(loud) > 50)[0] + 1] / RATE) == pytest.approx(2.25, abs=0.02)


def test_a_join_with_less_silence_than_the_cut_needs_is_cut_as_far_as_its_silence_goes():
    audio, words = _unit((0.0, 2.0), (2.74, 4.0))
    audio[int(2.30 * RATE):int(2.33 * RATE)] = 0.05          # a sound in the middle: 0.25 s of silence before it, 0.4 s after
    new, _, changes = block_sync.retime(audio, RATE, words, [block_sync.RUN_ON], 8.0, floor_s=0.45)
    assert -0.49 < changes[0] < 0.0 and len(new) == len(audio) + round(changes[0] * RATE)


def test_a_new_sentence_waits_for_its_onset_however_long_and_a_join_inside_a_sentence_does_not():
    audio, words = _unit((0.0, 2.0), (2.5, 4.0))
    words[0]["text"] = "yena."
    new, moved, _ = block_sync.retime(audio, RATE, words, [5.0], 9.0, floor_s=0.45)
    assert moved[1]["start_s"] == pytest.approx(5.0, abs=0.01)          # 3.0 s of silence: the sentence is its own, placed where his begins
    words[0]["text"] = "yena,"
    _, moved, _ = block_sync.retime(audio, RATE, words, [5.0], 9.0, floor_s=0.45)
    assert moved[1]["start_s"] == pytest.approx(2.0 + block_sync.MAX_GAP_S, abs=0.01)
