"""The agent's own weight count: timeline_fit lays a draft out from it, submit_dub checks it against the true weight (omnivoice_duration.weight)."""
from types import SimpleNamespace

from mathula_tv import omnivoice_duration as od
from mathula_tv.dub_workbench import Workbench


class _Voice:
    default_voice = "omni"

    def estimate_seconds(self, *args, **kwargs):                       # present only so the workbench knows the voice is OmniVoice
        raise AssertionError("the estimate of ours must not be asked for")

    def reference_for(self, group, root):
        return SimpleNamespace(text="a" * 100, seconds=8.0)              # weight 100 -> 0.08 s a unit of weight

    def unit_speed(self, group, root):
        return 1.0

    def _unit_stretch(self, group):
        return 1.0


def _bench():
    bench = object.__new__(Workbench)
    bench._tts = _Voice()
    bench.pronunciation_root = None
    bench.voices = {}
    bench.segments = [{"segment_id": "s1", "speaker_id": "SPEAKER_00", "start_ms": 0, "end_ms": 10000}]
    bench._omnivoice_band_pct = lambda window=None: 10.0
    return bench


def test_timeline_fit_lays_a_draft_out_from_the_agents_count_and_checks_it():
    text = "a" * 100 + " " + "b" * 49                                        # weight 100 + 0.2 + 49 = 149.2
    bench = _bench()
    out = bench.timeline_fit([{"segment_id": "s1", "text": text, "weight_count": 150.0}])
    row = out["sentences"][0]
    expected = round((od.SPEECH_FACTOR * 150.0 * 0.08 + od.EDGE_PAD_S) * 1000)
    assert row["estimated_ms"] == expected
    assert row["weight_check"]["within_1pct"] is True and "actual_weight" not in row["weight_check"] and "off_pct" not in row["weight_check"]


def test_timeline_fit_without_a_count_gives_no_layout_for_omnivoice():
    out = _bench().timeline_fit([{"segment_id": "s1", "text": "a" * 100}])
    row = out["sentences"][0]
    assert row["available"] is False and "weight_count" in row["note"]


def test_submit_check_names_a_miscount_and_the_units_sent_without_one():
    bench = _bench()
    items = [{"item_id": "u1", "zulu_text": "a" * 200}, {"item_id": "u2", "zulu_text": "b" * 50}]
    found = bench._weight_check(items, {"u1": 190.0}, ["u1", "u2"])
    row = found["units"][0]
    assert row["within_1pct"] is False and "too low by 3-10%" in row["reading"] and "actual_weight" not in row and "off_pct" not in row
    assert found["no_count"] == ["u2"] and found["note"]


def test_submit_check_is_silent_for_a_voice_that_is_not_omnivoice():
    bench = _bench()
    bench._tts = SimpleNamespace()
    assert bench._weight_check([{"item_id": "u1", "zulu_text": "x"}], {"u1": 1}, ["u1"]) == {}
