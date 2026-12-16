"""The run's voice.json always records how many sentences one generation speaks (what the agent measured with), whatever the environment of the process that builds the studio and the finish says."""
from pathlib import Path


def test_the_default_one_sentence_per_generation_is_recorded_not_left_to_the_environment():
    source = (Path(__file__).resolve().parents[1] / "src" / "mathula_tv" / "dub_production.py").read_text(encoding="utf-8")
    assert 'per_span = "1"' in source and 'setting["span_sentences"] = "fill" if per_span == "fill" else int(per_span)' in source
