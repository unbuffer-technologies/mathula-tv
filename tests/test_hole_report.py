from mathula_tv import dub_hole_repair, hole_report


def _answer():
    def w(start, end, text):
        return {"start": start, "end": end, "text": text}

    return {
        "units": [{"index": 0, "id": "unit-1"}, {"index": 1, "id": "unit-2"}],
        "sentences": [
            {"unit": 0, "index": 0, "words": [w(0.0, 0.4, "a"), w(0.5, 0.9, "b"), w(1.0, 1.4, "c.")]},
            {"unit": 0, "index": 1, "words": [w(3.0, 3.4, "d"), w(3.5, 3.9, "e.")]},                 # a 1.6 s hole after "c.": the join waits for the English
            {"unit": 1, "index": 0, "words": [w(8.0, 8.4, "f"), w(8.5, 8.9, "g,"), w(9.8, 10.2, "h.")]},   # the voice's own 0.9 s pause inside one sentence
        ],
    }


ENGLISH = [(1.5, 2.0, "so"), (2.1, 2.8, "long"), (4.5, 5.5, "then"), (5.6, 6.9, "again"), (7.0, 7.6, "yes")]


def test_a_unit_that_ends_short_with_the_english_still_speaking_is_found_with_its_cause() -> None:
    found = hole_report.find(_answer(), {"unit-1": (0.0, 7.0), "unit-2": (8.0, 11.0)}, ENGLISH, lambda uid: [2.0])
    kinds = [h["kind"] for h in found]
    short = [h for h in found if h["kind"] == "unit_short"]
    assert "unit_short" in kinds and short[0]["unit"] == "unit-1" and short[0]["next_unit"] == "unit-2"
    assert short[0]["unit_ends_before_window_s"] == 3.1 and short[0]["english_inside_s"] >= 2.0
    assert [h["kind"] for h in found if h["kind"] != "unit_short"] == ["held", "inside"]               # the matched wait and the voice's own pause are reported, never repaired
    assert [h["kind"] for h in hole_report.repairable(found)] == ["unit_short"]
    assert hole_report.over_english(found) == short[0]["english_inside_s"]


def test_a_sentence_that_ends_after_the_english_phrase_for_the_next_has_begun_is_an_overrun() -> None:
    found = hole_report.find(_answer(), {"unit-1": (0.0, 4.0), "unit-2": (8.0, 11.0)}, ENGLISH, lambda uid: [0.6])
    over = [h for h in found if h["kind"] == "overrun"]
    assert over and over[0]["sentence"] == 0 and over[0]["late_s"] == 0.8 and over[0]["english_phrase_begins_s"] == 0.6


def test_a_unit_that_fills_its_window_is_not_open() -> None:
    found = hole_report.find(_answer(), {"unit-1": (0.0, 3.9), "unit-2": (8.0, 11.0)}, ENGLISH, lambda uid: [2.0])
    assert not [h for h in found if h["kind"] == "unit_short"]


def test_the_agents_task_names_each_hole_with_its_cause_and_each_grammar_finding() -> None:
    found = hole_report.find(_answer(), {"unit-1": (0.0, 7.0), "unit-2": (8.0, 11.0)}, ENGLISH, lambda uid: [2.0])
    grammar = {"unit-2": [{"phrase": "ku-MK party", "problem": "class 9 locative", "fix": "kwi-MK party"}]}
    items = [{"item_id": "unit-1", "zulu_text": "A b c. D e."}, {"item_id": "unit-2", "zulu_text": "F g, h."}]
    text = dub_hole_repair.reason(found, grammar, items)
    assert "unit-1 ENDS 3.10 s BEFORE ITS WINDOW" in text and "A b c. D e." in text and "never write '!'" in text
    assert "unit-2 GRAMMAR" in text and "kwi-MK party" in text
    assert dub_hole_repair.units_to_repair(found, grammar) == ["unit-1", "unit-2"]


def test_a_unit_that_runs_into_the_next_unit_is_a_collision_with_its_cause() -> None:
    def w(start, end, text):
        return {"start": start, "end": end, "text": text}

    answer = {"units": [{"index": 0, "id": "unit-3"}, {"index": 1, "id": "unit-4"}],
              "sentences": [{"unit": 0, "index": 0, "words": [w(70.0, 70.5, "a"), w(76.3, 78.6, "sebeqalile?")]}, {"unit": 1, "index": 0, "words": [w(77.0, 77.3, "Yebo,"), w(77.4, 77.9, "ngicabanga")]}]}
    found = hole_report.find(answer, {"unit-3": (57.28, 76.135), "unit-4": (76.92, 122.38)}, [(77.0, 78.0, "Yeah")], None)
    hits = [h for h in found if h["kind"] == "collision"]
    assert hits and hits[0]["unit"] == "unit-3" and hits[0]["next_unit"] == "unit-4" and hits[0]["overlap_s"] == 1.6 and hits[0]["window_end_s"] == 76.14
    assert hole_report.repairable(found) and hole_report.over_english(found) >= 1.6
    text = dub_hole_repair.reason(found, {}, [{"item_id": "unit-3", "zulu_text": "A sebeqalile?"}])
    assert "unit-3 RUNS 1.60 s INTO unit-4" in text and "cut it" in text and "do not touch unit-4" in text


def test_the_agents_measured_length_is_set_against_the_finished_one_per_unit() -> None:
    groups = [{"group_id": "unit-1", "start_ms": 0, "end_ms": 11700, "measured_ms": 11200}, {"group_id": "unit-2", "start_ms": 12600, "end_ms": 56600, "measured_ms": 43783}, {"group_id": "unit-9", "start_ms": 0, "end_ms": 1, "measured_ms": 0}]
    answer = {"units": [{"index": 0, "id": "unit-1", "start_s": 0.0, "end_s": 11.2}, {"index": 1, "id": "unit-2", "start_s": 12.6, "end_s": 53.1}],
              "sentences": [{"unit": 0, "index": 0}, {"unit": 1, "index": 0}, {"unit": 1, "index": 1}, {"unit": 1, "index": 2}]}
    rows = hole_report.compare_measured(groups, answer)
    assert [(r["unit"], r["finished_minus_measured_ms"], r["sentences"]) for r in rows] == [("unit-1", 0, 1), ("unit-2", -3283, 3)]


def test_the_service_places_the_blocks_of_a_unit_by_default() -> None:
    from mathula_tv import dub_service_mcp

    env = dub_service_mcp.STANDING_ENV
    assert env["OMNIVOICE_ANCHOR_BLOCKS"] == "450" and env["OMNIVOICE_ANCHOR_RUN_ON_BELOW_MS"] == "300" and env["OMNIVOICE_CLAUSE_PAUSES"] == "0/740"
    assert env["OMNIVOICE_SPAN_SENTENCES"] == "1" and env["OMNIVOICE_NATURAL_PACE"] == "1"          # one sentence to a generation, each asked for its natural length (2026-12-27)
    assert "MATHULA_FIT_LOOP" not in env


def test_open_clip_gives_the_agent_each_speakers_reference_pace_to_work_lengths_out_with() -> None:
    from types import SimpleNamespace

    from mathula_tv import omnivoice_duration as od
    from mathula_tv.dub_workbench import Workbench

    bench = object.__new__(Workbench)
    reference = SimpleNamespace(text="Nice to meet you.", seconds=1.6)
    bench._tts = SimpleNamespace(default_voice="v", reference_for=lambda group, root: reference, speaker_pace={"SPEAKER_01": 15.0})
    bench.pronunciation_root = None
    bench.segments = [{"segment_id": "a", "speaker_id": "SPEAKER_00", "start_ms": 0, "end_ms": 3000}, {"segment_id": "b", "speaker_id": "SPEAKER_01", "start_ms": 3000, "end_ms": 6000},
                      {"segment_id": "c", "speaker_id": "SPEAKER_00", "start_ms": 6000, "end_ms": 9000}]
    found = bench._length_formula_inputs()
    assert sorted(found["speakers"]) == ["SPEAKER_00", "SPEAKER_01"]
    first = found["speakers"]["SPEAKER_00"]
    assert first["seconds_per_weight"] == round(1.6 / od.weight("Nice to meet you."), 4) and first["speech_stretch_percent"] == 0.0
    assert found["speakers"]["SPEAKER_01"]["speech_stretch_percent"] == 15.0 and "weight(text) * seconds_per_weight" in found["note"]
