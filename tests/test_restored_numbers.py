"""A figure the recogniser heard survives restoration."""
import json

from mathula_tv import restored_numbers as rn


def test_the_same_figure_written_differently_is_no_change():
    assert rn.values("400 ,000 rand") == rn.values("four hundred thousand Rand") == rn.values("400,000 Rand")


def test_a_year_said_as_two_numbers_is_one_year():
    assert rn.values("twenty twenty six") == rn.values("2026") and rn.values("nineteen eighty four") == rn.values("1984")


def test_a_swapped_year_is_put_back(tmp_path):
    native = tmp_path / "native_dub"
    native.mkdir()
    path = native / "pass1_restored_transcript.json"
    path.write_text(json.dumps({"segments": [{"segment_id": "s3", "start_ms": 43000, "source_text": "this year february 2026 they were cut", "restored_text": "This year, February 2024, they were cut."}]}), encoding="utf-8")
    lines = rn.check(tmp_path, fix=True)
    assert len(lines) == 1 and "put back" in lines[0]
    assert json.loads(path.read_text(encoding="utf-8"))["segments"][0]["restored_text"] == "This year, February 2026, they were cut."


def test_an_added_figure_is_only_reported(tmp_path):
    native = tmp_path / "native_dub"
    native.mkdir()
    path = native / "pass1_restored_transcript.json"
    before = json.dumps({"segments": [{"segment_id": "s1", "source_text": "they owe money", "restored_text": "They owe 500 rand."}]})
    path.write_text(before, encoding="utf-8")
    assert rn.check(tmp_path, fix=True) and path.read_text(encoding="utf-8") == before
