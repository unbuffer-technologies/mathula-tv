"""sentence_plan: a draft laid out as the render places it, from the agent's own weight counts, before any synthesis."""
from types import SimpleNamespace

from mathula_tv.dub_workbench import Workbench


def _english():
    # (start_s, end_s) of three phrases: 0-4, 6-10, 12-16 (absolute seconds); each phrase is a run of words
    words = []
    for a, b in ((0.0, 4.0), (6.0, 10.0), (12.0, 16.0)):
        for k in range(8):
            t = a + (b - a) * k / 8
            words.append({"text": "w", "start": t, "end": t + (b - a) / 9})
    return words


class _Bank:
    def refined_words(self):
        return _english()


class _Voice:
    anchor_blocks = 450

    def estimate_seconds(self, *args, **kwargs):
        raise AssertionError("not asked for")

    def reference_for(self, group, root):
        return SimpleNamespace(text="a" * 100, seconds=8.0)              # 0.08 s a unit of weight

    def unit_speed(self, group, root):
        return 1.0

    def _unit_stretch(self, group):
        return 1.0

    def bank_for(self, root):
        return _Bank()

    def block_targets(self, group, spans, root):                         # the English phrases answering sentences 2 and 3 begin 6 s and 12 s after the first word
        return [6.0, 12.0][: len(spans) - 1], 16.0


def _bench():
    bench = object.__new__(Workbench)
    bench._tts = _Voice()
    bench.pronunciation_root = None
    bench.voices = {}
    bench.segments = [{"segment_id": "s1", "speaker_id": "SPEAKER_00", "start_ms": 0, "end_ms": 16000}]
    return bench


def _unit(counts):
    return {"item_id": "u1", "start_ms": 0, "end_ms": 16000, "sentences": [{"text": f"sentence {i}", "weight_count": c} for i, c in enumerate(counts, 1)]}


def test_a_sentence_that_ends_before_its_english_phrase_does_names_the_weight_to_add():
    out = _bench().sentence_plan([_unit([20.0, 60.0, 60.0])])          # 20 weight = ~1.5 s: the speaker talks until 4 s; a join holds at most 1.4 s, so the silence over his talking is that 1.4 s
    row = out["units"][0]
    assert row["dead_air"][0]["after_sentence"] == 1 and 1.0 < row["dead_air"][0]["over_speech_s"] <= 1.4
    assert row["dead_air"][0]["weight_to_add_to_sentence"]["n"] == 1 and row["dead_air"][0]["weight_to_add_to_sentence"]["about"] >= 15
    assert "actual" not in str(row)


def test_sentences_that_fill_their_phrases_leave_no_dead_air():
    out = _bench().sentence_plan([_unit([60.0, 60.0, 60.0])])          # 60 weight = ~4.5 s a sentence: each ends as its phrase does
    row = out["units"][0]
    assert not row.get("dead_air") and not row.get("late")


def test_a_sentence_that_runs_past_the_next_phrase_start_is_named_late_with_the_weight_to_cut():
    out = _bench().sentence_plan([_unit([110.0, 55.0, 55.0])])         # 110 weight = ~8.2 s: sentence 2 should start at 6 s, starts about 8.6 s
    row = out["units"][0]
    assert row["late"][0]["sentence"] == 2 and row["late"][0]["starts_late_s"] > 1.0 and row["late"][0]["about"] > 5


def test_a_unit_with_a_sentence_missing_its_count_is_not_planned():
    bad = _unit([20.0, 60.0, 60.0])
    del bad["sentences"][1]["weight_count"]
    row = _bench().sentence_plan([bad])["units"][0]
    assert row["available"] is False and "weight_count" in row["note"]
