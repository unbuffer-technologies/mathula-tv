import io

import numpy as np
import soundfile as sf

from mathula_tv import omnivoice_tts as ot


def _bank(tmp_path, level_db, monkeypatch, env="1"):
    monkeypatch.setenv("OMNIVOICE_LEVEL", env)
    rate = 24000
    t = np.arange(rate * 6) / rate
    audio = (np.sin(2 * np.pi * 200 * t) * 10 ** (level_db / 20.0) * 1.414).astype("float32")          # a tone of the given RMS level
    path = tmp_path / "a.wav"
    sf.write(str(path), audio, rate)
    words = [{"word": f"w{i}", "start": 0.2 + i * 0.9, "end": 0.9 + i * 0.9, "raw_speaker": "A"} for i in range(6)]
    bank = ot.ReferenceBank.__new__(ot.ReferenceBank)
    bank.audio_path, bank.cache_dir, bank.words = path, None, words
    return bank


def _rms_db(wav):
    audio, _ = sf.read(io.BytesIO(wav), dtype="float32")
    return 20 * np.log10(float(np.sqrt(np.mean(audio ** 2))))


def test_a_quiet_source_is_brought_up_to_the_speech_level_in_the_clips_cut_from_it(tmp_path, monkeypatch):
    bank = _bank(tmp_path, -46.0, monkeypatch)
    assert 21.0 < bank.speech_gain_db() <= ot.LEVEL_MAX_BOOST_DB
    assert abs(_rms_db(bank._clip(0.2, 2.0)) - ot.LEVEL_TARGET_DBFS) < 2.0


def test_a_source_that_is_loud_enough_is_cut_as_recorded(tmp_path, monkeypatch):
    bank = _bank(tmp_path, -22.0, monkeypatch)
    assert bank.speech_gain_db() == 0.0
    assert abs(_rms_db(bank._clip(0.2, 2.0)) - (-22.0)) < 0.5


def test_the_level_can_be_switched_off(tmp_path, monkeypatch):
    bank = _bank(tmp_path, -46.0, monkeypatch, env="0")
    assert bank.speech_gain_db() == 0.0
