import numpy as np
import pytest
import soundfile as sf

from mathula_tv.omnivoice_tts import ReferenceBank

RATE = 24000


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("OMNIVOICE_CLEAR_OPENING", "1")          # the rule is off unless asked for


def _bank(tmp_path, first_level):
    """Eight words of 0.5 s each; the first at ``first_level`` of the others."""
    t = np.arange(int(0.5 * RATE)) / RATE
    tone = 0.3 * np.sin(2 * np.pi * 220 * t)
    audio = np.concatenate([tone * first_level] + [tone] * 7).astype("float32")
    path = tmp_path / "source.wav"
    sf.write(path, audio, RATE)
    words = [{"text": x, "start": i * 0.5, "end": i * 0.5 + 0.5, "raw_speaker": "A", "confidence": 1.0} for i, x in enumerate(["So", "we", "are", "yet", "to", "hear", "from", "them."])]
    chosen = {"start": 0.0, "end": 4.0, "text": "So we are yet to hear from them.", "speaker": "A"}
    return ReferenceBank(words, {"A": "A"}, path), chosen


def test_a_quiet_first_word_is_left_out_of_the_clip_and_of_its_text(tmp_path):
    bank, chosen = _bank(tmp_path, 0.15)
    opens, text = bank.clear_opening(chosen)
    assert abs(opens - 0.44) < 0.02 and text == "We are yet to hear from them."
    ref = bank._reference(chosen, 0.0, 4.0)
    assert ref.start_s == 0.0 and abs(ref.opens_s - 0.44) < 0.02 and abs(ref.seconds - 3.56) < 0.02          # the clip keeps its name; only what the voice hears is shorter


def test_a_clip_that_opens_clearly_is_left_as_it_is(tmp_path, monkeypatch):
    bank, chosen = _bank(tmp_path, 1.0)
    assert bank.clear_opening(chosen) == (None, chosen["text"])
    bank, chosen = _bank(tmp_path, 0.15)
    monkeypatch.setenv("OMNIVOICE_CLEAR_OPENING", "0")
    assert bank.clear_opening(chosen) == (None, chosen["text"])


def test_a_pause_counted_into_the_first_word_is_cut_and_the_word_kept(tmp_path):
    bank, chosen = _bank(tmp_path, 1.0)
    audio, rate = sf.read(tmp_path / "source.wav", dtype="float32")
    audio[: int(0.3 * rate)] = 0.0          # 0.3 s of nothing, which the transcript gives to "So"
    sf.write(tmp_path / "source.wav", audio, rate)
    bank = ReferenceBank(bank.words, {"A": "A"}, tmp_path / "source.wav")
    opens, text = bank.clear_opening(chosen)
    assert abs(opens - 0.18) < 0.03 and text == chosen["text"]
