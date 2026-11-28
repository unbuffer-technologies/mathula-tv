from __future__ import annotations

import json
from pathlib import Path

from mathula_tv import voice_breaks as vb

COMMA = [
    {"class": "REL->V", "pause_with_comma": 0.08, "pause_without": 0.06}, {"class": "REL->V", "pause_with_comma": 0.06, "pause_without": 0.06},
    {"class": "REL->V", "pause_with_comma": 0.30, "pause_without": 0.06}, {"class": "REL->V", "pause_with_comma": 0.07, "pause_without": 0.06},
    {"class": "ADV->V", "pause_with_comma": 0.30, "pause_without": 0.06}, {"class": "ADV->V", "pause_with_comma": 0.28, "pause_without": 0.06},
]
PAIRS = [{"pause_one_text": 0.16}, {"pause_one_text": 0.43}, {"pause_one_text": 0.62}]
CUT = [{"class": "REL->V", "pause_full_stop": 0.06}, {"class": "REL->V", "pause_full_stop": 0.5}]


class FakeTagger:
    def __init__(self, tagged):
        self.tagged = tagged

    def tag_text(self, text):
        return self.tagged


def _table():
    return vb.build_table(COMMA, PAIRS, CUT)


def test_the_table_summarises_each_class_and_the_sentence_boundaries():
    t = _table()
    rel = t["classes"]["REL->V"]
    assert rel["n"] == 4 and rel["median_added_s"] == 0.02 and rel["added_more_than_0_1_s_in"] == 1
    assert rel["full_stop_n"] == 2 and rel["full_stop_over_0_1_s_in"] == 1
    assert t["classes"]["ADV->V"]["median_added_s"] > 0.2 and "full_stop_n" not in t["classes"]["ADV->V"]
    assert t["between_sentences"] == {"n": 3, "min_s": 0.16, "max_s": 0.62, "median_s": 0.43}


def test_a_comma_at_a_boundary_the_voice_ignores_is_reported_with_what_was_measured():
    tagger = FakeTagger([("iqembu", "N05"), ("elineminyaka", "REL"), ("eyisithupha", "REL"), (",", "PUNC"), ("silethe", "V"), ("inkulumo", "N09"), (".", "PUNC")])
    notes = vb.notes_for("x", tagger, _table())
    assert len(notes) == 1 and notes[0]["between"] == "eyisithupha, silethe" and notes[0]["boundary"] == "REL->V"
    assert "median of 4 real sentences" in notes[0]["measured"] and "full stop" in notes[0]["measured"]


def test_a_comma_the_voice_honours_or_never_measured_is_not_mentioned():
    honoured = FakeTagger([("Kodwa", "CONJ"), ("ngempela", "ADV"), (",", "PUNC"), ("siyaphila", "V"), (".", "PUNC")])
    assert vb.notes_for("x", honoured, _table()) == []
    paused_anyway = {"classes": {"ADV->CONJ": {"n": 5, "pause_with_comma_s": 0.28, "pause_without_s": 0.10, "median_added_s": 0.0, "added_more_than_0_1_s_in": 2}}}
    conj = FakeTagger([("Kodwa", "ADV"), (",", "PUNC"), ("kanti", "CONJ")])
    conj.tagged = [("impela", "ADV"), (",", "PUNC"), ("kodwa", "CONJ"), ("a", "V")]
    assert vb.notes_for("x", conj, paused_anyway) == []                                   # it added nothing only because the boundary already paused
    unknown = FakeTagger([("a", "N05"), (",", "PUNC"), ("b", "FOR")])
    assert vb.notes_for("x", unknown, _table()) == []
    punct = FakeTagger([("a", "N05"), (",", "PUNC"), ("\u201c", "PUNC"), ("b", "V")])
    assert vb.notes_for("x", punct, _table()) == []


def test_check_is_quiet_without_a_table_or_a_comma_and_a_flag_otherwise(tmp_path: Path, monkeypatch):
    vb._cache.clear()
    assert vb.check(tmp_path, "Sawubona, baba.") is None                                  # no table installed here
    folder = tmp_path / "grammar" / "comma_experiment"
    folder.mkdir(parents=True)
    (folder / vb.TABLE).write_text(json.dumps(_table()), encoding="utf-8")
    vb._cache.clear()
    assert vb.check(tmp_path, "Sawubona baba.") is None                                   # no comma
    monkeypatch.setattr(vb.zulu_pos.Tagger, "load", classmethod(lambda cls, work_dir: FakeTagger([("eyisithupha", "REL"), (",", "PUNC"), ("silethe", "V")])))
    flag = vb.check(tmp_path, "eyisithupha, silethe")
    assert flag["flag"] == "comma_the_voice_may_not_pause_at" and "24" not in flag["note"] and "3 of 3" in flag["note"] and "You decide" in flag["note"]
    vb._cache.clear()
