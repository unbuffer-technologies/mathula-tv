from mathula_tv import speech_density as sd


def _words(per_second: float, seconds: float, start: float = 0.0) -> list[dict]:
    """"ukulunga" (weight 8, and a space) spoken evenly at ``per_second`` points of text weight a second."""
    step = 8.2 / per_second
    out, at = [], start
    while at + step <= start + seconds + 1e-9:
        out.append({"text": "ukulunga", "start_s": at, "end_s": at + step * 0.9})
        at += step
    return out


def test_the_weight_is_the_voices_and_leaves_out_pause_markers_and_brackets():
    assert sd.text_weight("Sawubona baba") == 12                     # 12 letters and a space: 12.2
    assert sd.text_weight("Sawubona ~pause300 baba [laughs]") == 12
    assert sd.text_weight("Ngo-2024.") == 3 + 0 + 14 + 1             # "Ngo" 3, the hyphen 0.5, four digits 14, the full stop 0.5
    assert sd.text_weight("") == 0


def test_sentences_carry_their_own_weight():
    rows = sd.sentence_weights("Sawubona baba. Ngiyabonga kakhulu! Yebo?")
    assert [r["starts"] for r in rows][0] == "Sawubona baba." and [r["weight"] for r in rows] == [13, 18, 4]


def test_the_breath_is_a_tenth_of_the_window_between_0_3_and_1_5_seconds():
    assert sd.breath_margin_s(1.0) == 0.3 and sd.breath_margin_s(10.0) == 1.0 and sd.breath_margin_s(100.0) == 1.5


def test_the_budget_is_the_windows_weight_at_the_voices_pace_less_the_breath():
    b = sd.budget(14.0)                                              # (14 - 1.4) x 14.6 = 184 -> 185; 14 x 14.6 = 204 -> 205
    assert b == {"about": 185, "dense_from": 205, "breath_s": 1.4}
    slow = sd.budget(14.0, pace=12.0)
    assert slow["about"] == 150 and slow["dense_from"] == 170 and slow["voice_per_s"] == 12.0
    assert sd.reading(160, 14.0)["reading"].startswith("inside") and sd.reading(160, 14.0)["room_for_about"] == 25
    assert sd.reading(195, 14.0)["reading"].startswith("fills") and sd.reading(195, 14.0)["over_by_about"] == 10
    assert sd.reading(240, 14.0)["reading"].startswith("past")


def test_fit_advice_keeps_the_breath():
    over = sd.fit_advice(10000, 11000, 150)
    assert over["weight_to_change"] < 0 and over["at_budget"] is False
    room = sd.fit_advice(14000, 8000, 100)                             # 6 s short, 1.4 s breath, 80 ms a point: 4.6 s of room is 57 points
    assert room["weight_to_change"] == 58 and room["ms_per_weight"] == 80.0 and room["at_budget"] is False
    assert sd.fit_advice(14000, 13000, 150)["at_budget"] is True
    assert sd.fit_advice(0, 100, 5) is None and sd.fit_advice(100, 100, 0) is None


def test_a_reference_clips_pace_follows_its_own_pace_and_speed():
    quick = sd.voice_pace("a fairly long sentence spoken at pace", 2.0)
    slow = sd.voice_pace("a fairly long sentence spoken at pace", 3.0)
    assert quick and slow and quick > slow > 0 and sd.voice_pace("", 3.0) is None
    assert sd.voice_pace("a fairly long sentence spoken at pace", 3.0, 1.2) > slow


def test_sparse_stretches_are_where_the_speaker_talks_and_the_zulu_is_thin():
    words = _words(14.0, 10.0) + _words(6.0, 10.0, start=10.0) + _words(6.0, 10.0, start=20.0)
    talking = [(0.0, 10.0), (10.0, 20.0)]              # the speaker is silent in the last stretch: thin Zulu there is not a gap to fill
    found = sd.stretches(words, 30.0, english=talking)
    assert [(r["at_s"], r["to_s"]) for r in found["sparse"]] == [(10.0, 20.0)]
    assert found["sparse"][0]["room_weight"] >= 50
    assert "sparse" not in sd.stretches(words, 30.0)    # no English timing, no map
    assert sd.stretches(_words(14.0, 5.0), 5.0) is None


def test_check_texts_gives_the_exact_weight_by_sentence_and_the_budget_of_the_units_window():
    from mathula_tv.dub_workbench import Workbench

    wb = Workbench.__new__(Workbench)
    wb.last_items = [{"item_id": "u1", "start_ms": 0, "end_ms": 14000}]
    text = "Saneliseke kakhulu ngezivumelwano zethu zokubambisana ne-ActionSA ne-ANC. Lo mfelandawonye usimeme futhi uzinzile."
    view = wb._weight_view({"item_id": "u1", "zulu_text": text})["weight"]
    assert abs(view["total"] - sum(r["weight"] for r in view["sentences"])) <= 1 and len(view["sentences"]) == 2
    assert view["budget"]["budget_about"] == 185 and "note" in view
    again = wb._weight_view({"item_id": "u1", "zulu_text": text})["weight"]
    assert "note" not in again                                                      # said once
    no_window = wb._weight_view({"zulu_text": text, "start_ms": 0, "end_ms": 0})["weight"]
    assert "budget" not in no_window and wb._weight_view({"zulu_text": ""}) == {}
