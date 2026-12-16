import json
from pathlib import Path

from mathula_tv import source_audio_spans as sas


def _raw():
    def w(text, a, b):
        return {"text": text, "offsetMilliseconds": int(a * 1000), "durationMilliseconds": int((b - a) * 1000)}
    return {"durationMilliseconds": 20000, "combinedPhrases": [{"text": "x"}], "phrases": [
        {"text": "We go. Because wena busy", "offsetMilliseconds": 0, "durationMilliseconds": 9000, "speaker": 1, "locale": "en-ZA", "confidence": 0.9,
         "words": [w("We", 0, 0.4), w("go.", 0.4, 1.0), w("Because", 1.5, 2.0), w("wena", 2.5, 3.0), w("busy", 3.2, 3.8)]},
        {"text": "roboto roboto", "offsetMilliseconds": 10000, "durationMilliseconds": 2000, "speaker": 1, "locale": "en-ZA", "confidence": 0.5,
         "words": [w("roboto", 10, 11), w("roboto", 11, 12)]},
        {"text": "The organisation.", "offsetMilliseconds": 15000, "durationMilliseconds": 2000, "speaker": 1, "locale": "en-ZA", "confidence": 0.9,
         "words": [w("The", 15, 15.5), w("organisation.", 15.5, 17)]}]}


def test_words_inside_a_kept_stretch_are_taken_out_and_the_phrase_is_rebuilt_from_the_rest() -> None:
    cut = sas.drop_from_raw(_raw(), [{"start_s": 2.4, "end_s": 12.5, "language": "Sepedi"}])
    assert [p["text"] for p in cut["phrases"]] == ["We go. Because", "The organisation."]       # the all-Sepedi phrase is gone, the mixed one keeps its English words
    first = cut["phrases"][0]
    assert first["offsetMilliseconds"] == 0 and first["durationMilliseconds"] == 2000
    assert "roboto" not in cut["combinedPhrases"][0]["text"]


def test_spans_are_saved_loaded_in_order_and_ignore_nonsense(tmp_path: Path) -> None:
    sas.save(tmp_path, [{"start_s": 30, "end_s": 40, "language": "Sepedi"}, {"start_s": 5, "end_s": 6}, {"start_s": 9, "end_s": 8}])
    got = sas.load(tmp_path)
    assert [(s["start_s"], s["end_s"]) for s in got] == [(5.0, 6.0), (30.0, 40.0)]            # an end before its start is no stretch
    assert sas.load(tmp_path / "nowhere") == []
    assert sas.inside(got, 31, 33) and not sas.inside(got, 10, 12)
