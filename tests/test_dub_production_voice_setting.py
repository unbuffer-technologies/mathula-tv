"""The run's voice.json always records how many sentences one generation speaks (what the agent measured with), whatever the environment of the process that builds the studio and the finish says."""
from pathlib import Path


def test_the_default_one_sentence_per_generation_is_recorded_not_left_to_the_environment():
    source = (Path(__file__).resolve().parents[1] / "src" / "mathula_tv" / "dub_production.py").read_text(encoding="utf-8")
    assert 'per_span = "1"' in source and 'setting["span_sentences"] = "fill" if per_span == "fill" else int(per_span)' in source


def test_the_decided_speaker_pace_reaches_the_voice_the_agent_measures_with(monkeypatch):
    from types import SimpleNamespace

    from mathula_tv.dub_production import give_pace_to_voice

    monkeypatch.setenv("OMNIVOICE_PACE_PERCENT_SPEAKERS", "")          # recorded, so the test leaves the environment as it found it
    monkeypatch.delenv("OMNIVOICE_PACE_PERCENT_SPEAKERS")
    built = SimpleNamespace(speaker_pace={"SPEAKER_01": 5.0})
    give_pace_to_voice(SimpleNamespace(_tts=None), {"SPEAKER_00": 15.0})          # the voice is not built yet: it will read the environment
    import os

    assert os.environ["OMNIVOICE_PACE_PERCENT_SPEAKERS"] == "SPEAKER_00=15"
    give_pace_to_voice(SimpleNamespace(_tts=built), {"SPEAKER_00": 15.0, "SPEAKER_01": 10.5})          # built already: it is told
    assert built.speaker_pace == {"SPEAKER_00": 15.0, "SPEAKER_01": 10.5}
    monkeypatch.delenv("OMNIVOICE_PACE_PERCENT_SPEAKERS", raising=False)
    give_pace_to_voice(SimpleNamespace(_tts=built), {})          # nothing decided: nothing changes
    assert "OMNIVOICE_PACE_PERCENT_SPEAKERS" not in os.environ and built.speaker_pace == {"SPEAKER_00": 15.0, "SPEAKER_01": 10.5}

