from mathula_tv.dub_workbench import Workbench


def test_the_gap_to_the_window_is_shown_in_syllables_at_the_units_own_pace_and_keeps_the_units_breath():
    hint = Workbench._fit_hint(63660, 54000, 300)                       # 9660 ms short, 180 ms a syllable, breath 1.5 s, the budget (62.2 s x 3.9) is 240 syllables: no room
    assert hint["to_window_ms"] == 9660 and hint["ms_per_syllable"] == 180.0 and hint["breath_ms"] == 1500 and hint["at_budget"] is True and hint["syllables_to_change"] == 0
    room = Workbench._fit_hint(63660, 54000, 200)                       # 270 ms a syllable: 8160 ms of room beyond the breath = 30 syllables, but only 40 fit the budget
    assert room["syllables_to_change"] == 30 and room["at_budget"] is False and room["within_noise"] is False
    over = Workbench._fit_hint(10000, 10800, 40)                        # 800 ms past the window, 270 ms a syllable: take out about 3
    assert over["to_window_ms"] == -800 and over["syllables_to_change"] == -3 and over["at_budget"] is False
    assert Workbench._fit_hint(63660, 63444, 240)["within_noise"] is True                       # 216 ms short: inside the noise
    assert Workbench._fit_hint(10000, 9200, 30)["within_noise"] is True                          # 800 ms short, inside the 1 s breath of a 10 s window
    assert Workbench._fit_hint(63660, 0, 864) is None and Workbench._fit_hint(None, 1000, 10) is None and Workbench._fit_hint(1000, 900, 0) is None


def test_a_flagged_unit_carries_its_gap_and_the_note_is_said_once_in_a_measurement():
    group = {"group_id": "item-1", "gates": {}, "flags": ["overrun"], "window_ms": 63660, "measured_ms": 64800}
    entries = Workbench._with_texts([Workbench._flagged_entry(group)], [{"item_id": "item-1", "zulu_text": "uku " * 280}])
    assert entries[0]["to_fit"]["to_window_ms"] == -1140 and entries[0]["to_fit"]["syllables_to_change"] < 0
    assert "window_ms" not in entries[0] and "measured_ms" not in entries[0]                   # only the hint is shown
    assert "pace" in Workbench.FIT_NOTE and "within_noise" in Workbench.FIT_NOTE and "breath" in Workbench.FIT_NOTE