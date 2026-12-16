"""fit_plan: time fitting by the words, never by a duration marker."""
from __future__ import annotations

from mathula_tv import fit_plan as fp


def test_speech_that_ends_inside_its_window_needs_no_change():
    got = fp.plan(spoken_s=17.0, window_s=18.0, breath_s=1.0, words=40, syllables=90)
    assert got["mode"] == "fits" and "syllables" not in got


def test_a_short_unit_is_told_to_add_words_by_the_fill_ladder_with_no_marker():
    got = fp.plan(spoken_s=14.0, window_s=17.3, breath_s=1.0, words=25, syllables=74)
    assert got["mode"] == "words" and got["direction"] == "add" and got["syllables"] >= 10
    assert got["ladder"][0].startswith("rephrase") and not any("~" in step for step in got["ladder"]) and "marker" not in got
    assert got.get("limited")                         # 15% of 74 syllables is 11: the rest is the speaker's own pause


def test_a_small_gap_is_not_flagged_as_limited():
    got = fp.plan(spoken_s=15.4, window_s=17.3, breath_s=1.0, words=25, syllables=74)
    assert got["direction"] == "add" and not got.get("limited")


def test_a_unit_far_over_its_window_is_told_to_cut_by_rephrasing_then_fact_reduction():
    got = fp.plan(spoken_s=40.0, window_s=30.0, breath_s=1.5, words=90, syllables=190)
    assert got["mode"] == "words" and got["direction"] == "cut"
    assert got["ladder"][0].startswith("rephrase") and got["ladder"][1].startswith("fact reduction") and len(got["ladder"]) == 2
    assert got["syllables"] > 20 and got.get("limited")
