"""The agent sees the English speaker's pace beside the Zulu's."""
from __future__ import annotations

from mathula_tv import speech_density as sd


def _words(rate: float, count: int = 20, pause_at: int | None = None) -> list[dict]:
    out, t = [], 10.0
    for i in range(count):
        out.append({"text": "water", "start": t, "end": t + 0.8 / rate})
        t += 1.0 / rate + (0.8 if i == pause_at else 0.0)
    return out


def test_english_pace_counts_words_and_pauses():
    words = _words(2.5, pause_at=9)                                      # 2.5 words a second, one 0.8 s pause
    pace = sd.english_pace(words, 9.9, 40.0)
    assert 2.0 < pace["words_per_s"] < 2.5
    assert pace["pause_share_pct"] >= 8
    assert pace["talking_syllables_per_s"] > pace["syllables_per_s"]


def test_a_window_with_few_words_has_no_pace_and_dub_pace_ignores_markers():
    assert sd.english_pace(_words(2.5, count=3), 9.9, 40.0) == {}
    pace = sd.dub_pace("Sawubona bo ngiyabonga ~compress20", 2.0)
    assert pace["words_per_s"] == 1.5                                    # three words; the marker is not one
