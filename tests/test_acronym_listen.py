import json

import numpy as np
import soundfile as sf

from mathula_tv import acronym_listen as al
from mathula_tv import omnivoice_duration as od


class FakeListener:
    def __init__(self, phones):
        self.phones = phones

    def decode_timed(self, wav):
        return [(p, i * 0.1, i * 0.1 + 0.1) for i, p in enumerate(self.phones)]


def _unit(tmp_path, words):
    audio = tmp_path / "u.wav"
    sf.write(str(audio), np.zeros(48000, dtype="float32"), 24000)
    audio.with_suffix(".omnivoice.json").write_text(json.dumps({"natural": {"words": words}}), encoding="utf-8")
    return audio


def _words(acronym="we-EFF,", acronym_s=0.8):
    ordinary = ["Ngithe", "umholi", "wethu", "uthe", "akukho", "lutho", "oluzoshintsha", "lokhu"]
    out, t = [], 0.0
    for i, w in enumerate(ordinary[:4]):
        out.append({"span": 0, "text": w, "start_s": t, "end_s": t + 0.4}); t += 0.45
    out.append({"span": 0, "text": acronym, "start_s": t, "end_s": t + acronym_s}); t += acronym_s + 0.05
    for w in ordinary[4:]:
        out.append({"span": 0, "text": w, "start_s": t, "end_s": t + 0.4}); t += 0.45
    return out


def test_a_spelled_acronym_is_found_with_its_prefix_and_other_capitals_are_not():
    assert al.acronym_parts("we-EFF,") == ("we-", "EFF")
    assert al.acronym_parts("EFF") == ("", "EFF")
    assert al.acronym_parts("ActionSA") is None and al.acronym_parts("Eskom") is None and al.acronym_parts("ngo-2018") is None
    assert al.readable("EFF") and al.readable("EMS") and not al.readable("ANC") and not al.readable("DA")


def test_the_phones_of_a_good_draw_say_nothing_is_wrong():
    out = al.read_phones(["j", "e", "iː", "ɛ", "f", "ɛ", "f"], "ye-", "EFF")
    assert out["notes"] == [] and out["heard"] == "E, EF, EF"


def test_a_missing_e_a_missing_letter_and_an_echo_are_each_said_plainly():
    no_e = al.read_phones(["w", "eɪ", "ɛ", "f", "ɛ"], "we-", "EFF")          # L take1, "E is swallowed"
    assert any("no E heard" in n for n in no_e["notes"])
    short = al.read_phones(["o", "w", "e", "iː", "ɛ", "f"], "we-", "EFF")     # L take0, "second F is swallowed"
    assert any("1 of 2" in n for n in short["notes"])
    echo = al.read_phones(["iː", "ɛ", "f", "iː", "ɛ", "f", "ɛ", "f"], "we-", "EFF")          # N take1, "we-EF-EFF"
    assert any("extra sounds" in n for n in echo["notes"]) and echo["heard"] == "E, EF, EF, +1 extra"


def test_after_a_prefix_ending_in_i_the_e_is_not_judged():
    out = al.read_phones(["j", "iː", "ɛ", "f", "ɛ", "f"], "yi-", "EFF")          # the same phones as a good i-EFF; the ear heard yi-EFF's E swallowed
    assert out["notes"] == [] and out["e_checkable"] is False and out["heard"] is None


def test_check_unit_gives_timing_for_every_acronym_and_phones_only_for_readable_ones(tmp_path):
    audio = _unit(tmp_path, _words("we-EFF,", 0.8))
    out = al.check_unit(audio, listener=FakeListener(["w", "e", "iː", "ɛ", "f", "ɛ", "f"]))
    row = out["acronyms"][0]
    assert row["word"] == "we-EFF," and row["seconds"] == 0.8 and row["typical_seconds"] > 0 and row["notes"] == []
    assert "can be wrong" in out["note"]
    other = al.check_unit(_unit(tmp_path, _words("ku-ANC", 0.5)), listener=FakeListener(["x"]))
    assert "notes" not in other["acronyms"][0] and other["acronyms"][0]["word"] == "ku-ANC"


def test_a_unit_without_an_acronym_or_without_word_times_shows_nothing(tmp_path):
    plain = _words()
    plain = [w for w in plain if "EFF" not in w["text"]]
    assert al.check_unit(_unit(tmp_path, plain), listener=FakeListener([])) is None
    assert al.check_unit(tmp_path / "missing.wav") is None


def test_the_estimate_counts_a_spelled_acronym_as_the_time_its_letters_take_and_leaves_the_voices_own_weight_alone():
    assert od.weight("Ngithe we-EFF, futhi") == od.estimated_weight("Ngithe we-EFF, futhi")
    more = od.estimated_weight("Ngithe we-EFF, futhi", od.ACRONYM_FACTOR)
    assert more > od.weight("Ngithe we-EFF, futhi")
    assert abs(more - od.weight("Ngithe we-EFF, futhi") - (od.ACRONYM_FACTOR - 1) * od.weight("we-EFF,")) < 1e-9
    ref = "Siyabonga kakhulu ngokuza kwenu namhlanje"
    plain = od.estimate_seconds(["Ngithe uthi we-EFF, futhi ngiyabonga"], [], ref, 3.0)
    assert od.estimate_seconds(["Ngithe uthi we-EFF, futhi ngiyabonga"], [], ref, 3.0, acronym_factor=od.ACRONYM_FACTOR) > plain
    assert od.estimate_seconds(["Ngithe uthi ngiyabonga kakhulu"], [], ref, 3.0, acronym_factor=od.ACRONYM_FACTOR) == od.estimate_seconds(["Ngithe uthi ngiyabonga kakhulu"], [], ref, 3.0)


def test_the_finish_list_finds_acronyms_in_the_studios_sentences_and_says_where_to_listen(tmp_path):
    track = tmp_path / "t.wav"
    sf.write(str(track), np.zeros(24000 * 120, dtype="float32"), 24000)
    words = [{"text": w["text"], "start": w["start_s"] + 60.0, "end": w["end_s"] + 60.0} for w in _words("we-EFF,", 0.8)]
    sentences = [{"unit": 3, "index": 0, "words": words}]
    rows = al.track_rows(track, sentences, listener=FakeListener(["w", "eɪ", "ɛ", "f", "ɛ"]))
    assert len(rows) == 1 and rows[0]["unit"] == 3 and rows[0]["at_s"] > 60
    lines = al.report(rows)
    assert len(lines) == 1 and lines[0].startswith("1:0") and "no E heard" in lines[0]
    assert al.report(al.track_rows(track, sentences, listener=FakeListener(["w", "e", "iː", "ɛ", "f", "ɛ", "f"]))) == []
