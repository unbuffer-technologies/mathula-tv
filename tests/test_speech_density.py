from mathula_tv import speech_density as sd


def _words(per_second: float, seconds: float, start: float = 0.0) -> list[dict]:
    """Four-syllable words ("ukulunga") spoken evenly at ``per_second`` syllables a second."""
    step = 4 / per_second
    out, at = [], start
    while at + step <= start + seconds + 1e-9:
        out.append({"text": "ukulunga", "start_s": at, "end_s": at + step * 0.9})
        at += step
    return out


def test_a_unit_at_the_spoken_zulu_pace_lists_nothing():
    found = sd.stretches(_words(3.9, 30.0), 30.0)
    assert found["fastest"] == []
    assert abs(found["times_reference"] - 1.0) < 0.1


def test_a_packed_first_stretch_is_named_with_its_seconds():
    words = _words(6.0, 10.0) + _words(3.9, 20.0, start=10.0)
    found = sd.stretches(words, 30.0)
    assert [(r["at_s"], r["to_s"]) for r in found["fastest"]] == [(0.0, 10.0)]
    assert found["fastest"][0]["times_reference"] > 1.4


def test_the_fastest_come_first_and_at_most_three_are_shown():
    words = _words(5.5, 10.0) + _words(7.0, 10.0, start=10.0) + _words(6.0, 10.0, start=20.0) + _words(5.8, 10.0, start=30.0) + _words(3.9, 10.0, start=40.0)
    found = sd.stretches(words, 50.0)
    rates = [r["per_s"] for r in found["fastest"]]
    assert len(rates) == 3 and rates == sorted(rates, reverse=True)


def test_a_short_unit_is_not_compared_and_pauses_count_as_time():
    assert sd.stretches(_words(6.0, 5.0), 5.0) is None
    words = _words(8.0, 5.0)                      # eight a second for half the stretch and then silence: four a second over it
    found = sd.stretches(words, 10.0)
    assert found["fastest"] == []


def test_the_note_names_the_reference_and_asks_for_fewer_syllables_not_a_gate():
    text = sd.note()
    assert "3.9" in text and "fewer syllables" in text


def test_the_syllable_count_is_exact_and_leaves_out_pause_markers_and_brackets():
    assert sd.text_syllables("Sawubona baba") == 6
    assert sd.text_syllables("Sawubona ~pause300 baba [laughs]") == 6
    assert sd.text_syllables("njenge-ANC") == 2 + 3                    # the prefix as a word, the acronym as its letters
    assert sd.text_syllables("") == 0


def test_sentences_carry_their_own_syllables():
    rows = sd.sentence_syllables("Sawubona baba. Ngiyabonga kakhulu! Yebo?")
    assert [r["syllables"] for r in rows] == [6, 7, 2] and rows[0]["starts"] == "Sawubona baba."


def test_the_breath_is_a_tenth_of_the_window_between_0_3_and_1_5_seconds():
    assert sd.breath_margin_s(1.0) == 0.3 and sd.breath_margin_s(10.0) == 1.0 and sd.breath_margin_s(100.0) == 1.5


def test_the_budget_is_the_windows_syllables_at_spoken_pace_less_the_breath_and_dense_is_a_quarter_over():
    b = sd.budget(14.0)                                              # (14 - 1.4) x 3.9 = 49.1 -> 50; 14 x 3.9 x 1.25 = 68.3 -> 70
    assert b == {"about": 50, "dense_from": 70, "breath_s": 1.4}
    assert sd.reading(40, 14.0)["reading"].startswith("inside") and sd.reading(40, 14.0)["room_for_about"] == 10
    assert sd.reading(60, 14.0)["reading"].startswith("above") and sd.reading(60, 14.0)["over_by_about"] == 10
    assert sd.reading(92, 14.0)["reading"].startswith("packed")       # the first 14 s of job 498abe36 were 92 syllables


def test_fit_advice_keeps_the_breath_and_never_adds_past_the_budget():
    over = sd.fit_advice(10000, 11000, 30)
    assert over["syllables_to_change"] < 0
    room = sd.fit_advice(14000, 8000, 20)                              # 6 s short, 1.4 s breath, 400 ms a syllable: 4.6 s of room is 12 to add, and the budget (50) leaves 30
    assert room["syllables_to_change"] == 12 and room["at_budget"] is False
    capped = sd.fit_advice(14000, 8000, 45)                            # 178 ms a syllable: 26 to add against 5 left in the budget
    assert capped["syllables_to_change"] == 5 and capped["at_budget"] is True
    assert sd.fit_advice(0, 100, 5) is None and sd.fit_advice(100, 100, 0) is None


def test_check_texts_gives_the_exact_syllables_by_sentence_and_the_budget_of_the_units_window():
    from mathula_tv.dub_workbench import Workbench

    wb = Workbench.__new__(Workbench)
    wb.last_items = [{"item_id": "u1", "start_ms": 0, "end_ms": 14000}]
    text = "Saneliseke kakhulu ngezivumelwano zethu zokubambisana ne-ActionSA ne-ANC. Lo mfelandawonye usimeme futhi uzinzile."
    view = wb._syllable_view({"item_id": "u1", "zulu_text": text})["syllables"]
    assert view["total"] == sum(r["syllables"] for r in view["sentences"]) and len(view["sentences"]) == 2
    assert view["budget"]["budget_about"] == 50 and "note" in view
    again = wb._syllable_view({"item_id": "u1", "zulu_text": text})["syllables"]
    assert "note" not in again                                                      # said once
    no_window = wb._syllable_view({"zulu_text": text, "start_ms": 0, "end_ms": 0})["syllables"]
    assert "budget" not in no_window and wb._syllable_view({"zulu_text": ""}) == {}


def test_a_voice_that_speaks_faster_than_spoken_zulu_leaves_the_window_unfilled_at_the_budget():
    b = sd.budget(100.9, pace=5.0)                      # the pace job 498abe36's voice spoke at
    assert b["about"] == 390 and b["fills_at_voice_pace"] == 495 and b["unspoken_at_budget_s"] == 21.0
    assert "fills_at_voice_pace" not in sd.budget(100.9)


def test_fit_advice_names_the_silence_left_when_the_unit_is_at_its_budget():
    room = sd.fit_advice(100920, 79000, 391)           # at the budget, 21.9 s short of the window at 202 ms a syllable
    assert room["at_budget"] is True and room["left_after_budget_ms"] > 15000


def test_a_reference_clips_pace_in_zulu_syllables_a_second_follows_its_own_pace():
    quick = sd.voice_pace("a fairly long sentence spoken at pace", 1.5)
    slow = sd.voice_pace("a fairly long sentence spoken at pace", 3.0)
    assert quick and slow and quick > slow > 0 and sd.voice_pace("", 3.0) is None


def test_sparse_stretches_are_where_the_speaker_talks_and_the_zulu_is_thin():
    words = _words(3.9, 10.0) + _words(1.5, 10.0, start=10.0) + _words(1.5, 10.0, start=20.0)
    talking = [(0.0, 10.0), (10.0, 20.0)]              # the speaker is silent in the last stretch: thin Zulu there is not a gap to fill
    found = sd.stretches(words, 30.0, english=talking)
    assert [(r["at_s"], r["to_s"]) for r in found["sparse"]] == [(10.0, 20.0)]
    assert found["sparse"][0]["room_syllables"] >= 20
    assert "sparse" not in sd.stretches(words, 30.0)    # no English timing, no map


def test_the_workbench_knows_when_the_speaker_is_talking_in_a_window():
    from mathula_tv.dub_workbench import Workbench

    wb = Workbench.__new__(Workbench)
    wb._episode = lambda: {"clip_id": "c"}
    wb._source_word_timings = lambda clip: [{"text": "a", "start": 10.0, "end": 10.4}, {"text": "b", "start": 10.5, "end": 11.0}, {"text": "c", "start": 14.0, "end": 14.5}, {"text": "d", "start": 99.0, "end": 99.5}]
    assert wb._english_speaking(10000, 20000) == [(0.0, 1.0), (4.0, 4.5)]          # a 0.4 s pause breaks the run; a word outside the window is not in it
    assert wb._english_speaking(5000, 5000) is None


def test_open_clip_gives_the_voices_own_pace_and_the_silence_the_budget_would_leave():
    from mathula_tv.dub_workbench import Workbench

    wb = Workbench.__new__(Workbench)
    wb._omnivoice_ms = lambda text, speaker, start, end: int(sd.text_syllables(text) / 5.0 * 1000)          # a voice that speaks five syllables a second
    seg = wb._segment_pace({"start_ms": 0, "end_ms": 100920, "speaker_id": "S"})
    assert seg["voice_syllables_per_s"] == 5.0 and seg["unspoken_at_budget_s"] == 21.0 and seg["syllables_to_fill_at_voice_pace"] == 495
    wb._omnivoice_ms = lambda *a: None
    assert wb._segment_pace({"start_ms": 0, "end_ms": 1000}) == {}
