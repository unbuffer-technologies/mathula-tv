from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from mathula_tv import omnivoice_duration as od
from mathula_tv.dub_workbench import Workbench
from mathula_tv.omnivoice_tts import OmniVoiceTTSBackend, ReferenceBank


def _words(text: str, start: float, end: float, speaker: str = "S0") -> list[dict]:
    tokens = text.split()
    step = (end - start) / len(tokens)
    return [
        {
            "text": tok,
            "start": round(start + i * step, 3),
            "end": round(start + (i + 1) * step, 3),
            "raw_speaker": speaker,
            "confidence": 0.95,
        }
        for i, tok in enumerate(tokens)
    ]


def _make_bank(tmp_path: Path, words: list[dict], speaker_of_raw: dict[str, str], total_s: float = 120.0) -> ReferenceBank:
    audio = tmp_path / "source.wav"
    sf.write(str(audio), np.zeros(int(total_s * 16000), dtype=np.float32), 16000)
    return ReferenceBank(words, speaker_of_raw, audio)


def _bank_and_backend(tmp_path: Path):
    slow = " ".join(["slow"] * 7) + "."                # a slow clip, 0-6.8 s
    quick = " ".join(["rapidly"] * 16) + "."            # a quick clip, 10-17.6 s
    words = _words(slow, 0.0, 6.8, "S0") + _words(quick, 10.0, 17.6, "S0")
    bank = _make_bank(tmp_path, words, {"S0": "SPEAKER_00"}, total_s=25.0)
    backend = OmniVoiceTTSBackend(client=SimpleNamespace(), bank_factory=lambda _root: bank)
    return bank, backend


def test_the_unit_speed_is_the_plain_speed_for_every_window(tmp_path: Path) -> None:
    _bank, backend = _bank_and_backend(tmp_path)
    for w in ((0, 6_800), (10_000, 17_600)):
        assert backend.unit_speed({"speaker_id": "SPEAKER_00", "start_ms": w[0], "source_end_ms": w[1]}, tmp_path) == backend.speed


def test_the_agents_length_guide_is_for_the_speed_the_unit_is_measured_at(tmp_path: Path) -> None:
    _bank, backend = _bank_and_backend(tmp_path)
    wb = Workbench.__new__(Workbench)
    wb._tts = backend
    wb.pronunciation_root = tmp_path
    for index, (start, end) in enumerate(((0, 6_800), (10_000, 17_600))):
        segments = [{"segment_id": f"seg-{index}", "speaker_id": "SPEAKER_00", "start_ms": start, "end_ms": end}]
        group = {"speaker_id": "SPEAKER_00", "start_ms": start, "source_end_ms": end}
        guide = wb._omnivoice_guide(segments)
        ref = backend.reference_for(group, tmp_path)
        speed = backend.unit_speed(group, tmp_path)
        seconds = (end - start) / 1000.0
        assert guide[f"seg-{index}"] == max(5, int(round(od.chars_to_fill(seconds, ref.text, ref.seconds, speed) / 5)) * 5)
