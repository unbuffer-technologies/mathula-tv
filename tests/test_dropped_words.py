from __future__ import annotations

from mathula_tv import dropped_words as dw

WORDS = [  # the end of unit 8 of job 667cc6a1: "...turning the city around. Now what they need, they had two years."
    {"text": "around.", "start": 193.5, "end": 193.9}, {"text": "Now", "start": 194.08, "end": 194.46}, {"text": "what", "start": 194.46, "end": 194.8},
    {"text": "they", "start": 194.8, "end": 195.0}, {"text": "need,", "start": 195.0, "end": 195.32}, {"text": "they", "start": 195.36, "end": 195.56},
    {"text": "had", "start": 195.56, "end": 195.76}, {"text": "two", "start": 195.76, "end": 195.94}, {"text": "years.", "start": 195.94, "end": 196.16},
    {"text": "Now", "start": 196.16, "end": 196.4},
]


def test_a_false_start_at_the_end_of_the_unit_is_found_with_its_seconds():
    found = dw.left_out(WORDS, "turning the city around. They had two years.", 193400, 196160)
    assert found["seconds"] == 1.24                                  # "Now what they need," 194.08 -> 195.32
    assert found["stretches"][0] == {"said": "Now what they need,", "seconds": 1.24, "at": "0.7 s into the unit, 0.8 s before it ends"}


def test_a_dropped_stretch_that_touches_the_end_of_the_window_is_said_to_sit_at_the_end():
    words = [{"text": "so", "start": 0.0, "end": 0.3}, {"text": "that", "start": 0.3, "end": 0.6}, {"text": "uh", "start": 0.7, "end": 1.2}, {"text": "yes", "start": 1.3, "end": 1.9}]
    assert dw.left_out(words, "so that", 0, 1900)["stretches"][0]["at"] == "the end of the unit"
    assert {"said": "so", "seconds": 0.3, "at": "the start of the unit"} in dw.left_out(words, "that yes", 0, 1900)["stretches"]


def test_nothing_is_reported_when_the_english_carries_every_word_or_only_a_name_was_corrected():
    assert dw.left_out(WORDS, "around. Now what they need, they had two years.", 193400, 196160) is None
    words = [{"text": "kenny", "start": 0.0, "end": 0.4}, {"text": "spoke", "start": 0.4, "end": 0.8}]
    assert dw.left_out(words, "Canny spoke", 0, 800) is None


def test_a_stretch_the_english_rewords_is_not_counted_as_left_out():
    words = [{"text": w, "start": i * 0.25, "end": i * 0.25 + 0.25} for i, w in enumerate("I am on record to say you know that if".split())]
    assert dw.left_out(words, "I am on record saying that if", 0, 2500) is None


def test_the_longest_stretches_are_shown_and_the_rest_counted():
    words, t = [], 0.0
    for i in range(7):
        words += [{"text": f"w{i}", "start": t, "end": t + 0.3}, {"text": "uh", "start": t + 0.3, "end": t + 0.3 + 0.1 * (i + 1)}]
        t += 0.4 + 0.1 * (i + 1)
    found = dw.left_out(words, " ".join(f"w{i}" for i in range(7)), 0, int(t * 1000) + 100)
    assert len(found["stretches"]) == dw.SHOWN and found["more_stretches"] == 3
    assert found["stretches"][0]["seconds"] >= found["stretches"][-1]["seconds"]


def test_a_unit_is_found_from_the_english_the_agent_copied():
    english = [("seg-1", "Well thank you, Bongi."), ("seg-2", "We are a hive of activity."), ("seg-3", "Now")]
    assert dw.segments_for("Well thank you Bongi We are a hive of activity", english) == ["seg-1", "seg-2"]
    assert dw.segments_for("Now", english) == ["seg-3"]
    assert dw.segments_for("something the agent reworded", english) is None


def test_a_clause_the_english_moved_is_not_counted_as_dropped():
    said = "because it was late we left early".split()
    words = [{"text": w, "start": i * 0.3, "end": i * 0.3 + 0.3} for i, w in enumerate(said)]
    assert dw.left_out(words, "We left early because it was late", 0, 2100) is None
    found = dw.left_out(words, "We left early because late", 0, 2100)             # "it was" really is missing
    assert found and found["stretches"][0]["said"] == "it was" and found["seconds"] == 0.6
