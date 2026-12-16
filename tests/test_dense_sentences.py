"""A sentence the voice says faster than the pace ceiling allows is a signal of density to restructure."""
from __future__ import annotations

from mathula_tv import speech_density as sd


def _words(text: str, start: float, seconds: float):
    ws = text.split()
    step = seconds / len(ws)
    return [{"text": w, "start_s": round(start + i * step, 3), "end_s": round(start + (i + 1) * step - 0.02, 3)} for i, w in enumerate(ws)]


DENSE = "Futhi ngikholwa wukuthi lezo zingxoxo ezibalulekile zizovela ngokugcwele ezinhlelweni nasezinqubweni zangaphakathi enhlanganweni."
EASY = "Ngicabanga ukuthi siyakwamukela konke okubekwe yinhlangano mayelana nokubonisa isimo saleli qembu lapha esifundazweni."


def test_sentences_are_split_at_their_end_and_rated_without_the_silence_between_them():
    words = _words(EASY, 0.0, 10.0) + _words(DENSE, 11.0, 5.7)
    rows = sd.sentence_rates(words)
    assert len(rows) == 2 and rows[0]["seconds"] < 10.0 and rows[1]["start_s"] >= 11.0
    assert rows[1]["syllables_per_s"] > rows[0]["syllables_per_s"]


def test_only_the_sentence_denser_than_the_ceiling_with_its_margin_is_listed():
    words = _words(EASY, 0.0, 10.0) + _words(DENSE, 11.0, 5.7)
    found = sd.dense_sentences(words, 5.8)
    assert [r["text"].split()[0] for r in found] == ["Futhi"] and found[0]["syllables_per_s"] > 5.8 * sd.DENSE_MARGIN


def test_a_short_sentence_or_no_ceiling_lists_nothing():
    assert sd.dense_sentences(_words("Cha, ngiyabonga kakhulu.", 0.0, 1.0), 5.8) == []
    assert sd.dense_sentences(_words(DENSE, 0.0, 5.7), 0.0) == []


def test_the_silence_between_the_sentences_of_a_span_is_not_counted_against_the_ceiling():
    from mathula_tv.omnivoice_tts import OmniVoiceClient

    words = _words(EASY, 0.0, 10.0) + _words(DENSE, 11.0, 5.7)
    gap = OmniVoiceClient._between_sentences_s({"words": [words]}, 0, 1)
    assert 0.9 < gap < 1.2
    assert OmniVoiceClient._between_sentences_s({}, 0, 1) == 0.0
    aligner = [{"start": w["start_s"], "end": w["end_s"], "score": 0.9} for w in words]                      # what the service returns: times without text
    assert 0.9 < OmniVoiceClient._between_sentences_s({"words": [aligner]}, 0, 1, f"{EASY} {DENSE}") < 1.2
    assert OmniVoiceClient._between_sentences_s({"words": [aligner]}, 0, 1) == 0.0                           # no text to find the sentences in
