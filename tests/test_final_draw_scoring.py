"""A submit is scored on the take the render keeps (the voice draws a unit's names three times and keeps the clearest), not on the single take measure_tts makes:
that take can be 0.6-2.5 s longer than the kept one, and the dead air the viewer saw was invisible to the bar (job ec0b819e)."""
from __future__ import annotations

from types import SimpleNamespace

from mathula_tv import native_dub


def _paths(monkeypatch, tts):
    seen = []

    def fake_synthesize(**kwargs):
        seen.append(kwargs["output_path"])
        return SimpleNamespace(duration_ms=5000)

    monkeypatch.setattr(native_dub, "_synthesize_group", fake_synthesize)
    from mathula_tv.dub_fit import _group

    group = _group(item_id="u1", speaker_id="S", start_ms=0, end_ms=6000, source_text="Hello.")
    geometry = {"preferred_raw_ms": 6000, "maximum_usable_raw_ms": 6500, "source_window_ms": 6000, "mouth_close_early_tolerance_ms": 300, "mouth_close_late_tolerance_ms": 300}
    from pathlib import Path

    native_dub._measure_temporal_candidate(tts=tts, group=group, voice_info={"selected_voice": "v"}, candidate={"candidate_id": "measure", "spoken_text": "Sawubona."},
                                           geometry=geometry, output_root=Path("m"), round_number=0, force=False)
    return seen[0]


def test_a_measurement_of_the_final_draws_is_cached_apart_from_a_single_take(monkeypatch):
    one = _paths(monkeypatch, SimpleNamespace(name_draws=False))
    final = _paths(monkeypatch, SimpleNamespace(name_draws=True))
    plain = _paths(monkeypatch, SimpleNamespace())          # a voice with no draws (Azure): the key is what it always was
    assert one != final
    assert one == plain
