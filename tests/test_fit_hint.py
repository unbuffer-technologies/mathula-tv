from mathula_tv.dub_workbench import Workbench


def test_the_gap_to_the_window_is_shown_in_text_weight_at_the_units_own_pace_and_keeps_the_units_breath():
    over = Workbench._fit_hint(10000, 10800, 150)                        # 800 ms past the window, 72 ms a point: take out about 11
    assert over["to_window_ms"] == -800 and over["ms_per_weight"] == 72.0 and over["weight_to_change"] == -11 and over["at_budget"] is False
    room = Workbench._fit_hint(63660, 54000, 750)                       # 72 ms a point: 8160 ms of room beyond the 1.5 s breath
    assert room["breath_ms"] == 1500 and room["weight_to_change"] == 113 and room["at_budget"] is False and room["within_noise"] is False
    assert Workbench._fit_hint(63660, 63444, 240)["within_noise"] is True                       # 216 ms short: inside the noise
    assert Workbench._fit_hint(10000, 9200, 30)["within_noise"] is True                          # 800 ms short, inside the 1 s breath of a 10 s window
    assert Workbench._fit_hint(63660, 0, 864) is None and Workbench._fit_hint(None, 1000, 10) is None and Workbench._fit_hint(1000, 900, 0) is None


def test_a_flagged_unit_carries_its_gap_and_the_note_is_said_once_in_a_measurement():
    group = {"group_id": "item-1", "gates": {}, "flags": ["overrun"], "window_ms": 63660, "measured_ms": 64800}
    entries = Workbench._with_texts([Workbench._flagged_entry(group)], [{"item_id": "item-1", "zulu_text": "uku " * 280}])
    assert entries[0]["to_fit"]["to_window_ms"] == -1140 and entries[0]["to_fit"]["weight_to_change"] < 0
    assert "window_ms" not in entries[0] and "measured_ms" not in entries[0]                   # only the hint is shown
    assert "pace" in Workbench.FIT_NOTE and "within_noise" in Workbench.FIT_NOTE and "breath" in Workbench.FIT_NOTE