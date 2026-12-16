"""The fitting loop's four savings (the study of six jobs, 2026-12-08): measure_units, a regression that sends back only the unit that caused it, the per-unit bar, the later pushback."""
from __future__ import annotations

import json
from types import SimpleNamespace

from mathula_tv import dub_workbench
from mathula_tv.dub_agent import PUSHBACK_HOLES_SHARE, PUSHBACK_SHARE, unmet_targets
from mathula_tv.dub_workbench import Workbench


def _u(uid, start, end, *segments, text="zulu", speaker="S1"):
    return {"item_id": uid, "start_ms": start, "end_ms": end, "speaker_id": speaker, "zulu_text": text, "source_segment_ids": list(segments)}


FULL = [_u("a", 0, 4000, "s1"), _u("b", 4200, 8200, "s2", "s3"), _u("c", 12600, 16600, "s4")]


def _workbench(tmp_path):
    native = tmp_path / "native"
    native.mkdir()
    (native / "pass1_restored_transcript.json").write_text(json.dumps({"segments": [
        {"segment_id": f"s{i}", "start_ms": (i - 1) * 4200, "end_ms": (i - 1) * 4200 + 4000, "speaker_id": "S1", "restored_text": f"english {i}"} for i in range(1, 5)]}), encoding="utf-8")
    wb = Workbench(SimpleNamespace(load_labels=lambda clip: []), lambda: None)
    episode_dir = tmp_path / "ep"
    episode_dir.mkdir()
    wb.episode = {"clip_id": "c", "run_id": "r", "repeat": 1, "dir": str(episode_dir), "native": str(native), "tts_budget": 50, "tts_used": 0, "submissions": 0, "speed_policy": "natural"}
    wb.segments = [{"segment_id": f"s{i}", "start_ms": (i - 1) * 4200, "end_ms": (i - 1) * 4200 + 4000, "restored_text": f"english {i}"} for i in range(1, 5)]
    return wb


def _score_by_text(native, submission, **kwargs):
    """A unit whose text is 'long' overruns; the headline counts them."""
    items = submission["items"]
    groups = [{"group_id": i["item_id"], "flags": ["overrun"] if i["zulu_text"] == "long" else [], "collision_ms": 0, "collides_with": None, "gates": {}} for i in items]
    return {"groups": groups, "headline": {"gate_failures": 0, "groups_rushed": sum(1 for g in groups if g["flags"]), "collisions": 0, "cross_speaker_collisions": 0}, "gates": {}, "turns": []}


def test_measure_units_fills_the_window_the_next_unit_and_the_english_from_the_submission(tmp_path, monkeypatch):
    wb = _workbench(tmp_path)
    seen = []

    def fake_fit(tts, *, text, start_ms, end_ms, next_start_ms=None, speaker_id="", source_text="", **kwargs):
        seen.append((text, start_ms, end_ms, next_start_ms, source_text))
        return {"measured_ms": len(text) * 100, "window_ms": end_ms - start_ms, "direction": None, "fits_naturally": True, "required_speed_percent": 0.0, "audio_path": "x"}

    monkeypatch.setattr(dub_workbench, "measure_text_fit", fake_fit)
    assert wb.measure_units([{"item_id": "a", "zulu_text": "x"}])["error"] == "not_available_yet"          # before a submission there is nothing to measure against
    monkeypatch.setattr(dub_workbench, "score_submission_dir", _score_by_text)
    assert wb.submit_dub(FULL)["accepted"]
    out = wb.measure_units([{"item_id": "b", "zulu_text": "one"}, {"item_id": "b", "zulu_text": "two two"}, {"item_id": "nope", "zulu_text": "z"}])
    assert [r["item_id"] for r in out["results"]] == ["b", "b"] and out["unknown_item_ids"] == ["nope"]
    assert sorted(seen) == [("one", 4200, 8200, 12600, "english 2 english 3"), ("two two", 4200, 8200, 12600, "english 2 english 3")]
    assert wb.episode["tts_used"] == 2                                        # costs one measurement a text, like measure_tts_batch


def test_a_unit_that_broke_the_fit_goes_back_and_the_rest_of_the_submit_is_accepted(tmp_path, monkeypatch):
    wb = _workbench(tmp_path)
    monkeypatch.setattr(dub_workbench, "score_submission_dir", _score_by_text)
    assert wb.submit_dub(FULL)["accepted"]
    result = wb.submit_dub([_u("a", 0, 4000, "s1", text="better"), _u("c", 12600, 16600, "s4", text="long")], partial=True)
    assert result["accepted"] and "c" in result["auto_reverted"]
    texts = {u["item_id"]: u["zulu_text"] for u in wb.last_items}
    assert texts == {"a": "better", "b": "zulu", "c": "zulu"}                 # the good edit is in, the one that overran is back as it was
    assert wb.episode["submissions"] == 2


def test_with_nothing_to_send_back_the_rejection_stands(tmp_path, monkeypatch):
    wb = _workbench(tmp_path)
    monkeypatch.setattr(dub_workbench, "score_submission_dir", _score_by_text)
    assert wb.submit_dub(FULL)["accepted"]
    wb.last_items[2] = dict(wb.last_items[2], zulu_text="long")               # the accepted wording itself is the broken one: nothing earlier to return to
    wb.locked_segments = {"s4"}
    result = wb.submit_dub([_u("c", 12600, 16600, "s4", text="long")], partial=True)
    assert not result["accepted"] and "timing regression" in result["errors"][0]


def test_the_per_unit_bar_ignores_a_clip_wide_figure_the_viewer_cannot_see_and_still_catches_a_hole():
    clean = {"headline": {"residual_dead_air_pct": 2.29}, "units_ending_early": []}
    assert unmet_targets(clean, max_dead_air_pct=2.0) == []                   # 2.29% with no unit ending early is within the bar (4%)
    far = {"headline": {"residual_dead_air_pct": 4.5}, "units_ending_early": []}
    assert any("residual dead air" in m for m in unmet_targets(far, max_dead_air_pct=2.0))
    hole = {"headline": {"residual_dead_air_pct": 1.0}, "units_ending_early": [{"item_id": "unit-03", "ends_early_ms": 2871}]}
    assert any("unit-03" in m for m in unmet_targets(hole, max_dead_air_pct=2.0))
    without_view = {"headline": {"residual_dead_air_pct": 2.29}}              # a score with no per-unit view keeps the old bar
    assert any("residual dead air" in m for m in unmet_targets(without_view, max_dead_air_pct=2.0))


def test_a_run_with_a_unit_hole_is_sent_back_later_than_one_without():
    assert PUSHBACK_HOLES_SHARE > PUSHBACK_SHARE
